import json
import os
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
from langchain_classic.chains import create_retrieval_chain

load_dotenv()
data_dir = "dbv1/chroma_db"

# 1. Pydantic Schema for Multi-Query Generation
class MultiQueryOutput(BaseModel):
    queries: list[str] = Field(
        description="List of diverse search query variations targeting different angles."
    )

# 2. Embeddings & Vector Store Setup
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    embedding_function=embedding,
    persist_directory=data_dir,
    collection_metadata={"hnsw:space": "cosine"},
)

# Dense MMR Retriever
vector_retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 10, "lambda_mult": 0.5}
)

# Extract stored text directly from primary vectorstore for BM25
data = vectorstore.get()

documents = [
    Document(page_content=text, metadata=meta)
    for text, meta in zip(data["documents"], data["metadatas"])
]

bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 5

# 3. Hybrid Ensemble Retriever
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.3, 0.7]
)

# 4. LLM & Re-Ranker Setup
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY"),
)

re_ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2")

number_of_query_variations = 3

multi_desc_prompt = ChatPromptTemplate.from_messages([
    ("system", f"You are an AI search query optimizer. Generate {number_of_query_variations} search queries to retrieve relevant documents for a RAG system using distinct angles:\n"
               "1. Domain/Financial Terminology: Use technical or 10-K terms.\n"
               "2. Product & Service Breakdown: Target specific monetization channels.\n"
               "3. Strategic & Industry Perspective: Frame at a high-level business model perspective."),
    ("human", "{user_prompt}")
])

structured_llm = llm.with_structured_output(MultiQueryOutput)
multi_query_chain = multi_desc_prompt | structured_llm

# 5. Reciprocal Rank Fusion Function
def reciprocal_rank_fusion(results_list: list[list[Document]], k: int = 60) -> list[Document]:
    """Fuses multiple ranked lists of documents using RRF scoring: score(d) = sum(1 / (rank + k))"""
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

# 6. QA Chain & Chat History Setup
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
raag_chain = create_retrieval_chain()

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

# 7. Citation JSON Export Function
def export_citations_to_json(top_docs: list[Document], file_path: str = "citations.json"):
    citations_data = []
    
    for rank, doc in enumerate(top_docs[:10], 1):
        meta = doc.metadata or {}
        
        orig_content = {}
        if "original_content" in meta and isinstance(meta["original_content"], str):
            try:
                orig_content = json.loads(meta["original_content"])
            except Exception:
                orig_content = {}

        file_name = meta.get("source") or meta.get("file_name") or orig_content.get("file_name", "N/A")
        page_number = meta.get("page") or meta.get("page_number") or orig_content.get("page", "N/A")
        image_base64 = meta.get("images_base64") or orig_content.get("images_base64", [])
        table_html = meta.get("tables_html") or orig_content.get("tables_html", [])

        citations_data.append({
            "rank": rank,
            "content": doc.page_content,
            "file_name": file_name,
            "page_number": page_number,
            "image_base64": image_base64,
            "table_html_structure": table_html
        })

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(citations_data, f, indent=4, ensure_ascii=False)
        
    print(f"[+] Citations successfully saved to {file_path}")

# 8. Interactive Session Loop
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

            # Step A: Multi-Query Generation
            multi_queries = multi_query_chain.invoke({"user_prompt": user_prompt})

            # Step B: Hybrid Retrieval
            results_per_query = [
                ensemble_retriever.invoke(q) for q in multi_queries.queries
            ]

            # Step C: Reciprocal Rank Fusion
            final_fused_chunks = reciprocal_rank_fusion(results_per_query)

            # Step D: FlashRank Cross-Encoder Re-ranking
            passages = [
                {"id": idx, "text": doc.page_content, "meta": doc.metadata}
                for idx, doc in enumerate(final_fused_chunks)
            ]
            rerank_request = RerankRequest(query=user_prompt, passages=passages)
            reranked_results = re_ranker.rerank(rerank_request)

            top_k_docs = [
                Document(page_content=item["text"], metadata=item["meta"])
                for item in reranked_results[:10]
            ]

            # Step E: Export Citations to JSON if requested
            if fetch_citations in ["y", "yes"]:
                export_citations_to_json(top_k_docs)

            # Step F: Generate Response using Top Chunks & History
            response = chain_with_history.invoke(
                {"input": user_prompt, "context": top_k_docs},
                config=config
            )
            
            print(f"\nAI: {response}\n")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting session. Goodbye!")
            break
