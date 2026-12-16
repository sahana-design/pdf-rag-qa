import os
from dotenv import load_dotenv
from google import genai

from pdf_loader import extract_text_from_pdf
from chunker import chunk_pages
from vector_store import build_vector_store
from retriever import retrieve

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

LLM_MODEL = "gemini-3.5-flash-lite"


def answer_question(collection, question, top_k=4):
    """Retrieves relevant chunks and asks Gemini to answer from them."""
    retrieved = retrieve(collection, question, top_k=top_k)

    context = "\n\n".join(
        f"[Page {r['page']}]\n{r['text']}" for r in retrieved
    )

    prompt = f"""You are a helpful assistant that answers questions about a PDF document.
Use ONLY the context below to answer. If the answer is not in the context,
say "I could not find this in the document."
Mention the page number when you can.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    response = client.models.generate_content(model=LLM_MODEL, contents=prompt)
    return response.text, retrieved


if __name__ == "__main__":
    pages = extract_text_from_pdf("sample.pdf")
    chunks = chunk_pages(pages)
    collection = build_vector_store(chunks)

    questions = [
        "What internships has Sahana done?",
        "What is her CGPA?",
        "Does she know Java?",
    ]
    for q in questions:
        answer, _ = answer_question(collection, q)
        print(f"Q: {q}")
        print(f"A: {answer}\n")