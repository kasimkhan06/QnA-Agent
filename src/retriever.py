import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src.chunker import chunk_document

load_dotenv()


def create_knn_index(
    chunks: list[Document],
    model_name: str = "text-embedding-3-small",
) -> FAISS:
    """Create a FAISS IndexFlatIP using OpenAI embeddings."""
    embedding_model = OpenAIEmbeddings(model=model_name)

    return FAISS.from_documents(
        chunks,
        embedding=embedding_model,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


def find_similar(
    index: FAISS, query: str, top_k: int = 3
) -> list[tuple[Document, float]]:
    """Find similar chunks with cosine similarity scores."""
    return index.similarity_search_with_score(query, k=top_k)


def get_all_document_paths(data_dir: str = "data/") -> list[str]:
    """Return paths for all PDFs in data_dir."""
    file_paths = []
    for root, _, files in os.walk(data_dir):
        for file in sorted(files):
            if file.lower().endswith(".pdf"):
                file_paths.append(os.path.join(root, file))
    return file_paths


def get_all_document_paths(data_dir: str = "data/") -> list[str]:
    """Returns the path for all PDFs in data_dir."""
    file_paths = []
    for root, _, files in os.walk(data_dir):
        for file in sorted(files):
            if file.lower().endswith(".pdf"):
                file_paths.append(os.path.join(root, file))
    return file_paths


if __name__ == "__main__":
    documents_path = get_all_document_paths()

    all_doc_chunks = []
    for doc_path in documents_path:
        all_doc_chunks.extend(
            chunk_document(document_path=doc_path, chunk_size=1500, chunk_overlap=200)
        )

    query = "How does Self Attention Work?"

    knn_index = create_knn_index(chunks=all_doc_chunks)

    similar_docs = find_similar(knn_index, query=query, top_k=5)

    print(similar_docs[0][0].page_content)
    print(f"\n\n\n\nScore : {similar_docs[0][1]}")
