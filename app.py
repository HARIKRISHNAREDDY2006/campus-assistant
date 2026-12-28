import hashlib, pathlib, time
import streamlit as st
import rag

st.set_page_config(page_title="Campus Document Assistant", page_icon="📘")
st.title("Campus Document Assistant")
st.caption(f"Runs on this computer. Model: {rag.MODEL}. Page numbers are PDF page numbers.")

@st.cache_resource(show_spinner="Reading and indexing the document…")
def load(path, stamp):
    return rag.Index(path)

up = st.file_uploader("Upload a PDF (or save it as data/document.pdf)", type="pdf")
path = pathlib.Path("data/document.pdf")
if up:
    path = pathlib.Path("data") / f"upload-{hashlib.md5(up.getvalue()).hexdigest()[:8]}.pdf"
    path.write_bytes(up.getvalue())
if not path.exists():
    st.info("Add a PDF to begin.")
    st.stop()
try:
    index = load(str(path), path.stat().st_mtime)
    q = st.chat_input("Ask a question about the document")
    if q:
        st.chat_message("user").write(q)
        t = time.time()
        with st.spinner("Thinking…"):
            text, hits = rag.answer(index, q, "hybrid")
        with st.chat_message("assistant"):
            st.write(text)
            st.caption(f"{time.time() - t:.1f} seconds")
            st.markdown("**Passages given to the model**")
            for p, passage in hits:
                with st.expander(f"Page {p}"):
                    st.write(passage)
except Exception as e:
    st.error(f"{e}\n\nCheck that Ollama is running and both models are downloaded.")
