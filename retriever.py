from pdf_loader import extract_text_from_pdf
from chunker import chunk_pages
from vector_store import embed_texts, build_vector_store


def retrieve(collection, question, top_k=4):
    """Finds the top_k chunks most relevant to the question."""
    query_vector = embed_texts([question], task_type="RETRIEVAL_QUERY")[0]
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
    )
    retrieved = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append({"text": text, "page": meta["page"], "distance": dist})
    return retrieved


if __name__ == "__main__":
    pages = extract_text_from_pdf("sample.pdf")
    chunks = chunk_pages(pages)
    collection = build_vector_store(chunks)

    question = "What internships has Sahana done?"
    results = retrieve(collection, question)

    print(f"Question: {question}\n")
    for i, r in enumerate(results, start=1):
        print(f"--- Result {i} (page {r['page']}, distance {r['distance']:.3f}) ---")
        print(r["text"][:300])
        print()