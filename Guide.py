"""
Different Types of Searches
1.  Basic Similarity Search
    retriever = db.as_retriever(search_kwargs={"k": 3})

2.  Similarity with Score Threshold
    retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.3},
    )

3.  Maximum Marginal Relevance (MMR) Should be taken preserve   diversity in the query 
    retriever = db.as_retriever(
     search_type="mmr",
     search_kwargs={
         "k": 3,           Final number of docs
         "fetch_k": 10,     Initial pool to select from
         "lambda_mult": 0.5  0=max diversity, 1=max relevance
        }
    )

Multi Query Generation:
1. Built in Approach
from langchain.retrievers.multi_query import MultiQueryRetriever
retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(),
    llm=llm
)

2. Customized Apporach
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os

class QueryVariations(BaseModel):
    queries: list[str] = Field(
        description="A list of 3 diverse search queries targeting different operational angles."
    )

prompt = ChatPromptTemplate.from_messages([
    ("system", You are an AI search query optimizer. Your goal is to generate 3 search queries to retrieve relevant documents for a RAG system.

Do NOT simply rephrase the prompt. Instead, generate 3 queries following these distinct angles:
1. Domain/Financial Terminology: Use technical, balance-sheet, or 10-K terms (e.g., automotive gross margins, regulatory credits).

2. Product & Service Breakdown: Target specific monetization channels (e.g., FSD subscriptions, energy storage, Supercharger network).
3. Strategic & Industry Perspective: Frame the question at a high-level business model perspective.),
    ("human", "{question}")
])

# Chain composition using LCEL

llm = ChatGroq(
    model_name="openai/gpt-oss-20b",
    temperature=0,
    groq_api_key=os.getenv('GROQ_API_KEY')
)
query_chain = prompt | llm.with_structured_output(QueryVariations)
# Execution
response = query_chain.invoke({"question": "How does Tesla make money?"})
print(response.queries)

Reciprocal Rank Fusion
from collections import defaultdict
from langchain_core.documents import Document

def reciprocal_rank_fusion(chunk_lists: list[list[Document]], k: int = 60) -> list[Document]:
    Calculates RRF score using doc.id or metadata chunk_id for hashing.
    rrf_scores = defaultdict(float)
    doc_map = {}

    for chunks in chunk_lists:
        for rank, doc in enumerate(chunks, start=1):
            # Use metadata chunk_id or doc.id, falling back to content hash
            doc_id = doc.metadata.get("chunk_id") or getattr(doc, "id", None) or hash(doc.page_content)
            
            # Formula: RRF(d) = sum(1 / (k + rank))
            rrf_scores[doc_id] += 1.0 / (k + rank)
            
            # Retain document reference
            if doc_id not in doc_map:
                doc_map[doc_id] = doc

    # Sort documents by descending RRF score
    sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    return [doc_map[doc_id] for doc_id in sorted_doc_ids]

Hybrid Search
from langchain_community.retrievers import EnsembleRetriever, BM25Retriever

documents = [Document(page_content=chunk, metadata={"source": f"chunk_{i}"}) for i, chunk in enumerate(chunks)]

bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

print("Setting up Hybrid Retriever...")
hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3]  # Equal weight to vector and keyword search
)

Re-Ranking
from flashrank import Ranker, RerankRequest

ranker = Ranker(
    model_name="ms-marco-MiniLM-L-12-v2",
    max_length=512
)

query = "When was Google founded?"

passages = [
    {
        "id": 1,
        "text": "Google was founded in 1998 by Larry Page and Sergey Brin."
    },
    {
        "id": 2,
        "text": "Google Chrome is a web browser developed by Google."
    },
    {
        "id": 3,
        "text": "Alphabet Inc. is the parent company of Google."
    }
]

request = RerankRequest(
    query=query,
    passages=passages
)

results = ranker.rerank(request)

for result in results:
    print(result)
"""

"""
Retrival Pipeline Flow
User's Query -> Multi Query Generation -> Hybrid Search for Multi/Multiple Queries -> Reciprocal Rank Fusion on all the retrived chunks from Hybrid Search-> Re-Ranking -> Feed the LLM with Chunks and Original User Query
"""