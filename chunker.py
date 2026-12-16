from pdf_loader import extract_text_from_pdf


def chunk_pages(pages, chunk_size=400, overlap=80):
    """Splits page text into overlapping chunks. Returns a list of dicts."""
    chunks = []
    for page_num, text in pages:
        text = " ".join(text.split())  # clean extra spaces and line breaks
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append({"text": text[start:end], "page": page_num})
            if end >= len(text):
                break
            start = end - overlap
    return chunks


if __name__ == "__main__":
    pages = extract_text_from_pdf("sample.pdf")
    chunks = chunk_pages(pages)
    print(f"Total chunks: {len(chunks)}")
    for i, c in enumerate(chunks[:3]):
        print(f"\n--- Chunk {i + 1} (page {c['page']}, {len(c['text'])} chars) ---")
        print(c["text"])