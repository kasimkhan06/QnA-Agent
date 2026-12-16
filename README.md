# QnA-Agent

A modular, local-first retrieval and question-answering pipeline over PDFs, built with Python, LangChain (LCEL), FAISS, and Streamlit. It handles PDF ingestion, sliding-window chunking, dense embeddings, vector search, grounded OpenAI answer generation with source citations, and Docker deployment.

**Status: `v0.2.0`, dense retrieval + LCEL answer generation.** The pipeline retrieves relevant passages with cosine similarity scores and generates cited answers via OpenAI. Hybrid search (BM25 + RRF), cross-encoder reranking, and query rewriting are next on the [roadmap](#roadmap).

## What it does

1. **Ingests a PDF** and extracts text page by page while preserving page numbers and source filenames.
2. **Chunks** each page with a character-based sliding window (configurable chunk size and overlap).
3. **Embeds** chunks with `Qwen/Qwen3-Embedding-0.6B` via `langchain-huggingface`, using asymmetric query/document prompting and L2-normalised vectors.
4. **Searches** with an exact inner-product index (`FAISS IndexFlatIP`), equivalent to cosine similarity on normalised vectors.
5. **Generates grounded answers** through a LangChain Expression Language (`LCEL`) pipeline (`Retriever -> Formatter -> ChatPromptTemplate -> ChatOpenAI -> StrOutputParser`) with streaming output and source/page citations.

## Architecture

```mermaid
flowchart LR
    A[PDF] --> B[Page extraction<br/>pypdf]
    B --> C[Sliding-window chunks<br/>size + overlap]
    C --> D[Document embeddings<br/>Qwen3-Embedding-0.6B]
    D --> E[(FAISS IndexFlatIP)]
    Q[Question] --> F[Query embedding]
    F --> E
    E --> R[Top-k chunks<br/>score, page, text]
    R --> P[LCEL Prompt + ChatOpenAI]
    P --> G[Streaming Cited Answer]