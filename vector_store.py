import time
import os
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

from pdf_loader import extract_text_from_pdf
from chunker import chunk_pages

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    """Converts a list of texts into embedding vectors, retrying on rate limits."""
    all_embeddings = []
    for i in range(0, len(texts), 20):
        batch = texts[i:i + 20]
        for attempt in range(5):
            try:
                result = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    time.sleep(20)  # wait for the quota to reset, then retry
                else:
                    raise
        else:
            raise RuntimeError("Embedding failed after several retries.")
        all_embeddings.extend([e.values for e in result.embeddings])
    return all_embeddings


def build_vector_store(chunks, collection_name="pdf_chunks"):
    """Stores chunks and their embeddings in ChromaDB (in memory)."""
    chroma = chromadb.Client()
    try:
        chroma.delete_collection(collection_name)
    except Exception:
        pass
    collection = chroma.create_collection(name=collection_name)

    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    return collection


if __name__ == "__main__":
    pages = extract_text_from_pdf("sample.pdf")
    chunks = chunk_pages(pages)
    collection = build_vector_store(chunks)
    print(f"Chunks stored in ChromaDB: {collection.count()}")

    sample_vector = embed_texts([chunks[0]["text"]])[0]
    print(f"Each embedding has {len(sample_vector)} numbers")
    print(f"First 5 numbers: {sample_vector[:5]}")