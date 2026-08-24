import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

docs_path = "docs"
persistent_directory = "db/chroma_db"

# Clear existing stale/mismatched vector store
if os.path.exists(persistent_directory):
    shutil.rmtree(persistent_directory)

# 1. Load documents
loader = DirectoryLoader(docs_path, glob="*.txt", loader_cls=TextLoader)
documents = loader.load()

# 2. Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=0
)
chunks = text_splitter.split_documents(documents)

# 3. Local embedding model (Free, offline, unlimited)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Create vector store
print(
    f"Processing {len(chunks)} chunks locally and saving to {persistent_directory}..."
)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory=persistent_directory,
    collection_metadata={"hnsw:space": "cosine"},
)
print("✅ Ingestion complete!")