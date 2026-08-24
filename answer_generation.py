import os
from dotenv import load_dotenv
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

persistent_directory = "db/chroma_db"

# 1. Initialize the same local embedding model for querying
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Load vector database and setup retriever
vectorstore = Chroma(
    persist_directory=persistent_directory, embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"} 
)
retriever = vectorstore.as_retriever(
    search_type = 'similarity_score_threshold',
    search_kwargs ={
        'k':5,
        'score_threshold':0.3
    }
)

# 3. Initialize Groq LLM
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY"),
)

# 4. Create RAG Chain
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know.\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 5. Query the pipeline
query = "When was Google Founded?"
response = rag_chain.invoke({"input": query})

print(f"Question: {query}")
print(f"Answer:\n{response['answer']}")