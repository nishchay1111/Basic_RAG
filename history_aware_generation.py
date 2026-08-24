import os
import sys
from dotenv import load_dotenv

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()
DATA_DIR = "db/chroma_db"


embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    embedding_function=embedding,
    persist_directory=DATA_DIR,
    collection_metadata={"hnsw:space": "cosine"},
)

base_retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.4}, #Change the "score_threshold": 0.4 value based on the context of your files
)

llm = ChatGroq(
    model_name="openai/gpt-oss-20b", # Check if this model is Decomissioned in Groq Website
    temperature=0, #Change the temperature=0 value based on the context of your files
    groq_api_key=os.getenv("GROQ_API_KEY"),
)

contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

history_aware_retriever = create_history_aware_retriever(
    llm, base_retriever, contextualize_q_prompt
)

system_prompt = (
    "You are a strict RAG assistant. Answer the user's question using ONLY the provided context below. "
    "If the context is empty, blank, or does not contain the answer, you MUST reply with: "
    "'I do not have sufficient context from the uploaded documents to answer this question.' "
    "Do NOT use your pre-trained knowledge or outside information under any circumstances.\n\n"
    "Context:\n{context}" #Change the System Prompt based on the document context for optimal answers
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
    ]
)


question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

#Session Store
store = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


chain_with_history = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

def run_chat_session():
    session_id = input("Enter Session ID (default: 'user_session_123'): ").strip() or "user_session_123"
    show_citations = input("Do you like to retrieve the Chunks for Citation? (Y/n): ").strip().lower() in ["y", "yes"]
    config = {"configurable": {"session_id": session_id}}

    print(f"\n--- RAG Chat Session Active [{session_id}] ---")
    print("Type 'exit' or 'quit' to end the conversation.\n")

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                print("Exiting session. Goodbye!")
                break
            session_history = get_session_history(session_id).messages
            docs = history_aware_retriever.invoke(
                {"input": user_input, "chat_history": session_history}
            )

            if not docs:
                print("\nAI: I do not have relevant information in the provided documents to answer that.\n")
                if show_citations:
                    print("[No citations met the relevance score threshold]\n")
                continue

            response = chain_with_history.invoke({"input": user_input}, config=config)
            print(f"\nAI: {response['answer']}\n")

            
            if show_citations:
                retrieved_chunks = response.get("context", [])
                for i, chunk in enumerate(retrieved_chunks, 1):
                    source = chunk.metadata.get("source", chunk.metadata.get("filename", "Unknown File"))
                    page = chunk.metadata.get("page", chunk.metadata.get("page_number", "N/A"))
                    snippet = chunk.page_content[:150].strip()
                    print(f"[Citation {i} | File: {source} (Page {page})]")
                    print(f"Snippet: {snippet}...\n")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting session. Goodbye!")
            sys.exit(0)


if __name__ == "__main__":
    run_chat_session()