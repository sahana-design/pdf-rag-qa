import streamlit as st

from pdf_loader import extract_text_from_pdf
from chunker import chunk_pages
from vector_store import build_vector_store
from generator import answer_question

st.set_page_config(page_title="PDF Q&A (RAG)", page_icon="📄")
st.title("📄 Chat with your PDF")
st.caption("Upload a PDF and ask questions. Answers come only from your document (RAG + Gemini).")

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded is None:
    st.info("Upload a PDF to get started.")
else:
    # Build the index only when a new file is uploaded
    file_key = f"{uploaded.name}-{uploaded.size}"
    if st.session_state.get("file_key") != file_key:
        with st.spinner("Reading and indexing your PDF..."):
            pages = extract_text_from_pdf(uploaded)
            if not pages:
                st.error("No text found. This may be a scanned PDF. Try another file.")
                st.stop()
            chunks = chunk_pages(pages)
            st.session_state.collection = build_vector_store(chunks)
            st.session_state.file_key = file_key
            st.session_state.messages = []
            st.session_state.num_chunks = len(chunks)

    st.success(f"Ready! {len(pages) if 'pages' in locals() else ''} {uploaded.name} indexed "
               f"({st.session_state.num_chunks} chunks).")

    # Show previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Sources used"):
                    for s in msg["sources"]:
                        st.markdown(f"**Page {s['page']}**: {s['text'][:300]}...")

    # Chat input
    question = st.chat_input("Ask a question about the PDF")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer, sources = answer_question(
                        st.session_state.collection, question
                    )
                except Exception as e:
                    answer, sources = f"Something went wrong: {e}", []
            st.markdown(answer)
            if sources:
                with st.expander("Sources used"):
                    for s in sources:
                        st.markdown(f"**Page {s['page']}**: {s['text'][:300]}...")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )