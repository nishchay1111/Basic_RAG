import json
import os
import redis
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from flashrank import Ranker, RerankRequest
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()
data_dir = "dbv1/chroma_db"

r = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
try:
    r.ping()
    print("✅ Successfully connected to local Redis server.")
except redis.exceptions.ConnectionError:
    print("⚠️ Warning: Redis is offline. Table/Image retrieval from Redis will be unavailable.")
    r = None

class MultiQueryOutput(BaseModel):
    queries: list[str] = Field(
        description="List of diverse search query variations targeting different angles."
    )

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    embedding_function=embedding,
    persist_directory=data_dir,
    collection_metadata={"hnsw:space": "cosine"},
)

vector_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 10, "lambda_mult": 0.5}
)

data = vectorstore.get()

documents = [
    Document(page_content=text, metadata=meta)
    for text, meta in zip(data["documents"], data["metadatas"])
]

bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 5

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.3, 0.7]
)

llm = ChatGroq(
    model_name="openai/gpt-oss-20b",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY"),
)

re_ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")

number_of_query_variations = 3

multi_desc_prompt = ChatPromptTemplate.from_messages([
    ("system", f"You are an AI search query optimizer. Generate {number_of_query_variations} search queries to retrieve relevant documents for a RAG system using distinct angles:\n"
               "1. Domain/Financial Terminology: Use technical or 10-K terms.\n"
               "2. Product & Service Breakdown: Target specific monetization channels.\n"
               "3. Strategic & Industry Perspective: Frame at a high-level business model perspective.\n\n"
               "Respond ONLY with a valid JSON object matching exact format:\n"
               "{{\n"
               '  "queries": ["query 1", "query 2", "query 3"]\n'
               "}}"),
    ("human", "{user_prompt}")
])

structured_llm = llm.with_structured_output(MultiQueryOutput, method="json_mode")
multi_query_chain = multi_desc_prompt | structured_llm

def reciprocal_rank_fusion(results_list: list[list[Document]], k: int = 60) -> list[Document]:
    fused_scores = {}
    doc_map = {}

    for docs in results_list:
        for rank, doc in enumerate(docs):
            doc_id = doc.page_content
            if doc_id not in fused_scores:
                fused_scores[doc_id] = 0.0
                doc_map[doc_id] = doc
            
            fused_scores[doc_id] += 1.0 / (rank + 1 + k)

    reranked_tuples = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    return [doc_map[doc_id] for doc_id, _ in reranked_tuples]

def trim_context_documents(docs: list[Document], max_total_chars: int = 12000) -> list[Document]:
    """Ensures total context character count stays within Groq TPM limits."""
    selected_docs = []
    current_length = 0
    for doc in docs:
        doc_len = len(doc.page_content)
        if current_length + doc_len > max_total_chars:
            break
        selected_docs.append(doc)
        current_length += doc_len
    return selected_docs

system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know.\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)

store = {}

def session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    question_answer_chain,
    session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
)

def export_citations_to_json(top_docs: list[Document], file_path: str = "citations.json"):
    citations_data = []
    
    for rank, doc in enumerate(top_docs, 1):
        meta = doc.metadata or {}
        chunk_uuid = meta.get("chunk_uuid", "")

        page_numbers_raw = meta.get("page_numbers", "[]")
        try:
            page_numbers = json.loads(page_numbers_raw) if isinstance(page_numbers_raw, str) else page_numbers_raw
        except Exception:
            page_numbers = []

        tables = []
        if r and chunk_uuid and meta.get("table_count", 0) > 0:
            tbl_dict = r.hgetall(f"tbl:{chunk_uuid}")
            tables = [tbl_dict[k] for k in sorted(tbl_dict.keys(), key=int)]

        citations_data.append({
            "rank": rank,
            "chunk_id": meta.get("chunk_id", "N/A"),
            "chunk_uuid": chunk_uuid,
            "source_file": meta.get("source", "N/A"),
            "page_numbers": page_numbers,
            "content_types": meta.get("content_types", "").split(","),
            "summary_content": doc.page_content,
            "raw_text": meta.get("raw_text", ""),
            "tables_markdown": tables,
            "full_figure_key": meta.get("full_figure_key"),
            "atomic_image_key": meta.get("atomic_image_key")
        })

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(citations_data, f, indent=4, ensure_ascii=False)
        
    print(f"[+] Citations successfully saved to {file_path}")

if __name__ == "__main__":
    session_id = input("Enter Session ID (default: 'user_session_123'): ").strip() or "user_session_123"
    fetch_citations = input("Do you like to retrieve the Chunks for Citation? (Y/n): ").strip().lower() or "n"
    config = {"configurable": {"session_id": session_id}}
    
    print(f"\n--- RAG Chat Session Active [{session_id}] ---")
    print("Type 'exit' or 'quit' to end the conversation.\n")
    
    while True:
        try:
            user_prompt = input("You: ").strip()
            
            if not user_prompt:
                continue

            if user_prompt.lower() in ["exit", "quit", "q"]:
                print("Exiting session. Goodbye!")
                break

            multi_queries = multi_query_chain.invoke({"user_prompt": user_prompt})

            results_per_query = [
                ensemble_retriever.invoke(q) for q in multi_queries.queries
            ]

            final_fused_chunks = reciprocal_rank_fusion(results_per_query)

            passages = [
                {"id": idx, "text": doc.page_content, "meta": doc.metadata}
                for idx, doc in enumerate(final_fused_chunks)
            ]
            rerank_request = RerankRequest(query=user_prompt, passages=passages)
            reranked_results = re_ranker.rerank(rerank_request)

            all_top_docs = [
                Document(page_content=item["text"], metadata=item["meta"])
                for item in reranked_results[:10]
            ]

            if fetch_citations in ["y", "yes"]:
                export_citations_to_json(all_top_docs)

            synthesis_docs = trim_context_documents(all_top_docs[:4], max_total_chars=12000)

            response = chain_with_history.invoke(
                {"input": user_prompt, "context": synthesis_docs},
                config=config
            )
            
            print(f"\nAI: {response}\n")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting session. Goodbye!")
            break