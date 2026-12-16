from pypdf import PdfReader


def extract_text_from_pdf(pdf_path):
    """Reads a PDF and returns a list of (page_number, text) pairs."""
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append((i, text))
    return pages


if __name__ == "__main__":
    pages = extract_text_from_pdf("sample.pdf")
    print(f"Total pages with text: {len(pages)}")
    print("---- First page preview ----")
    print(pages[0][1][:500])