import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document

from src.chunker import chunk_document
from src.pipeline import build_rag_chain
from src.retriever import create_knn_index, find_similar

load_dotenv()

st.set_page_config(page_title="QnA-Agent — RAG Sandbox", layout="wide")


def ingest_uploaded_pdf(
    uploaded_file, chunk_size: int, overlap: int
) -> tuple[list[Document], object]:
    """Save Streamlit UploadedFile temporarily, chunk it, and build a FAISS index."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    try:
        chunks = chunk_document(
            document_path=tmp_path,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )
        # Preserve the original uploaded filename instead of the temp path
        for chunk in chunks:
            chunk.metadata["source"] = uploaded_file.name

        knn_index = create_knn_index(chunks=chunks)
        return chunks, knn_index
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# Initialize session state variables
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "index" not in st.session_state:
    st.session_state.index = None
if "indexed_meta" not in st.session_state:
    st.session_state.indexed_meta = ""

st.title("QnA-Agent — PDF RAG Sandbox")

# --- Sidebar: Document, Chunking & LLM Controls ---
with st.sidebar:
    st.header("1. Document & Chunking")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    chunk_size = st.slider(
        "Chunk Size (characters)",
        min_value=200,
        max_value=2000,
        value=1500,
        step=100,
    )
    overlap = st.slider(
        "Chunk Overlap (characters)",
        min_value=0,
        max_value=500,
        value=200,
        step=20,
    )

    if overlap >= chunk_size:
        st.error("Overlap must be smaller than chunk size.")

    build_clicked = st.button(
        "Build / Rebuild Index",
        type="primary",
        disabled=(uploaded_file is None or overlap >= chunk_size),
        use_container_width=True,
    )

    st.divider()
    st.header("2. Retrieval & LLM Settings")
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=15, value=5)
    model_name = st.selectbox(
        "OpenAI Model",
        options=["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        index=0,
    )

# --- Ingestion Trigger ---
if build_clicked and uploaded_file is not None:
    with st.spinner(f"Chunking and embedding '{uploaded_file.name}'..."):
        chunks, knn_index = ingest_uploaded_pdf(
            uploaded_file=uploaded_file,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        st.session_state.chunks = chunks
        st.session_state.index = knn_index
        st.session_state.indexed_meta = (
            f"{uploaded_file.name} | {len(chunks)} chunks "
            f"(size={chunk_size}, overlap={overlap})"
        )

# --- Status Banner ---
if st.session_state.index is not None:
    st.success(f"Active Index: **{st.session_state.indexed_meta}**")
else:
    st.info("Upload a PDF in the sidebar and click **Build / Rebuild Index** to start.")

# --- Query, LLM Answer & Retrieved Context ---
question = st.text_input(
    "Ask a question about your document:",
    placeholder="e.g., How does Self-Attention work?",
)

if question and st.session_state.index is not None:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not found. Check your .env file.")
        st.stop()

    # 1. Retrieve scored chunks so we can display them alongside the answer
    with st.spinner("Retrieving relevant chunks..."):
        scored_docs = find_similar(
            index=st.session_state.index,
            query=question,
            top_k=top_k,
        )

    # 2. Stream the grounded answer from the LCEL chain
    st.subheader("Answer")
    rag_chain = build_rag_chain(
        knn_index=st.session_state.index,
        top_k=top_k,
        model_name=model_name,
    )
    st.write_stream(rag_chain.stream(question))

    st.divider()

    # 3. Show the exact chunks passed to the LLM
    st.subheader(f"Retrieved Context ({len(scored_docs)} Chunks)")
    for rank, (doc, score) in enumerate(scored_docs, start=1):
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "N/A")
        header = f"#{rank} — Cosine Score: {score:.4f} | " f"{source} (Page {page})"
        with st.expander(header, expanded=(rank == 1)):
            st.write(doc.page_content)
