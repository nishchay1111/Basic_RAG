import json
import os
import base64
import uuid
import redis
from dotenv import load_dotenv
from markdownify import markdownify as md

from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage

load_dotenv()
file_path = './docs/Test.pdf'

r = redis.Redis(host='localhost', port=6379, db=0)

try:
    r.ping()
    print("✅ Successfully connected to local Redis server.")
except redis.exceptions.ConnectionError:
    print("❌ Error: Redis server is not running on localhost:6379.")
    print("   Run 'brew services start redis' in terminal to start it.")
    exit(1)

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    model_name="qwen/qwen3.6-27b",
    temperature=0,
    groq_api_key=os.getenv('GROQ_API_KEY')
)

elements = partition_pdf(
    filename=file_path,
    strategy='hi_res',
    infer_table_structure=True,
    extract_image_block_types=['Image'],
    extract_image_block_to_payload=True
)

chunks = chunk_by_title(
    elements,
    max_characters=3000,
    new_after_n_chars=2400,
    combine_text_under_n_chars=500
)

def separate_content_types(chunk):
    """Extract text, tables, images, and multi-page source metadata from a chunk."""
    chunk_metadata = getattr(chunk, "metadata", None)

    data = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
        "page_numbers": [],
        "source": os.path.basename(file_path)
    }

    if chunk_metadata is not None:
        source = getattr(chunk_metadata, "filename", None)
        if source:
            data["source"] = os.path.basename(source)

        page_set = set()
        if hasattr(chunk_metadata, "orig_elements"):
            for element in chunk_metadata.orig_elements:
                p_num = getattr(element.metadata, "page_number", None)
                if p_num is not None:
                    page_set.add(p_num)

        if not page_set:
            fallback_page = getattr(chunk_metadata, "page_number", None)
            if fallback_page is not None:
                page_set.add(fallback_page)

        data["page_numbers"] = sorted(list(page_set))

    if chunk_metadata is not None and hasattr(chunk_metadata, "orig_elements"):
        for element in chunk_metadata.orig_elements:
            element_type = type(element).__name__

            if element_type == "Table":
                data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                data["tables"].append(table_html)

            elif element_type == "Image":
                if (
                    hasattr(element, "metadata")
                    and hasattr(element.metadata, "image_base64")
                    and element.metadata.image_base64
                ):
                    data["types"].append("image")
                    data["images"].append(element.metadata.image_base64)

    data["types"] = list(set(data["types"]))
    return data

def chunk_summarizer(text: str, tables: list[str], images: list[str]) -> str:
    try:
        prompt_text = f"CONTENT TO ANALYZE:\nTEXT CONTENT:\n{text}\n\n"
        
        if tables:
            prompt_text += "TABLES (MARKDOWN):\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i+1}:\n{table}\n\n"

        if images:
            prompt_text += f"NOTE: This chunk contains {len(images)} image(s) (stored in Redis).\n\n"

        prompt_text += """
        YOUR TASK:
        Generate a comprehensive, searchable description that covers key facts, numbers, 
        and main topics.
        SEARCHABLE DESCRIPTION:"""

        message = HumanMessage(content=prompt_text)
        response = llm.invoke([message])
        return response.content
    except Exception as e:
        print(f"❌ AI summary failed: {e}")
        return f"{text[:300]}..."

langchain_documents = []
total_chunks = len(chunks)

for i, chunk in enumerate(chunks):
    current_chunk = i + 1
    chunk_uuid = str(uuid.uuid4())
    print(f" Processing chunk {current_chunk}/{total_chunks} [UUID: {chunk_uuid}]")
    
    content_data = separate_content_types(chunk)
    print(f"     Types found: {content_data['types']}")
    
    markdown_tables = [md(table_html) for table_html in content_data['tables']]

    if markdown_tables:
        table_mapping = {str(idx): tbl_md for idx, tbl_md in enumerate(markdown_tables)}
        r.hset(f"tbl:{chunk_uuid}", mapping=table_mapping)
        print(f"     → Stored {len(markdown_tables)} Markdown table(s) in Redis [tbl:{chunk_uuid}]")

    full_figure_key = None

    if content_data['images']:
        full_figure_b64 = content_data['images'][0]
        full_figure_binary = base64.b64decode(full_figure_b64)
        full_figure_key = f"fig:{chunk_uuid}"

        r.hset(full_figure_key, mapping={
            "image": full_figure_binary,
            "page_numbers": json.dumps(content_data["page_numbers"]),
            "source": content_data["source"],
            "chunk_id": current_chunk,
            "chunk_uuid": chunk_uuid,
        })
        print(f"     → Stored FULL figure in Redis [{full_figure_key}]")

        if len(content_data['images']) > 1:
            atomic_images = content_data['images'][1:]
            atomic_mapping = {
                str(idx): base64.b64decode(b64_str)
                for idx, b64_str in enumerate(atomic_images)
            }
            atomic_key = f"img:{chunk_uuid}"
            r.hset(atomic_key, mapping=atomic_mapping)
            print(f"     → Stored {len(atomic_images)} atomic image slice(s) in Redis [{atomic_key}]")
    else:
        full_figure_key = None

    if content_data['tables'] or content_data['images']:
        print("     → Creating AI summary for mixed content...")
        enhanced_content = chunk_summarizer(
            content_data['text'],
            markdown_tables,
            content_data['images']
        )
    else:
        print("     → Using raw text (no tables/images)")
        enhanced_content = content_data['text']
        
    atomic_image_key = f"img:{chunk_uuid}" if content_data['images'] and len(content_data['images']) > 1 else None

    doc = Document(
        page_content=enhanced_content,
        metadata={
            "chunk_id": current_chunk,
            "chunk_uuid": chunk_uuid,
            "source": content_data["source"],
            "page_numbers": json.dumps(content_data["page_numbers"]),
            "content_types": ",".join(content_data["types"]),
            "raw_text": content_data["text"],
            "table_count": len(markdown_tables),
            "image_count": len(content_data["images"]),
            "full_figure_key": full_figure_key,
            "atomic_image_key": atomic_image_key,
            "full_figure_present": bool(full_figure_key),
        }
    )
    langchain_documents.append(doc)

print(f"✅ Processed {len(langchain_documents)} chunks")


export_data = []
for doc in langchain_documents:
    metadata = doc.metadata.copy()

    if "page_numbers" in metadata:
        try:
            metadata["page_numbers"] = json.loads(metadata["page_numbers"])
        except (json.JSONDecodeError, TypeError):
            pass

    export_data.append({
        "chunk_id": metadata.get("chunk_id"),
        "chunk_uuid": metadata.get("chunk_uuid"),
        "enhanced_content": doc.page_content,
        "metadata": metadata
    })

filename = "chunks_export.json"
with open(filename, 'w', encoding='utf-8') as f:
    json.dump(export_data, f, indent=2, ensure_ascii=False)
print(f"✅ Exported {len(export_data)} chunks to {filename}")

vectorstore = Chroma.from_documents(
    documents=langchain_documents,
    embedding=embedding,
    persist_directory='dbv1/chroma_db',
    collection_metadata={"hnsw:space": "cosine"}
)
print("✅ Vector store successfully built!")