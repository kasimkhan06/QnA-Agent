import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

from src.chunker import chunk_document
from src.retriever import create_knn_index, find_similar, get_all_document_paths

load_dotenv()


def format_chunks(scored_docs: list[tuple[Document, float]]) -> str:
    """Formats the scored docs into Strings so that it can be passed in LCEL"""
    formatted = []
    for idx, (doc, score) in enumerate(scored_docs):
        source = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "N/A")
        formatted.append(
            f"[Chunk:{idx} | Source:{source}] | Page:{page} | Score:{score:.4f}\n"
            f"Content:{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


def build_rag_chain(knn_index, top_k: int = 5, model_name: str = "gpt-4o-mini"):
    """Assemble an LCEL RAG chain: Retrieve -> Format -> Prompt -> ChatOpenAI -> StrOutParser"""
    "#1 : Create a Runnable for Customer Retrieval Function"
    retriever_runnable = RunnableLambda(
        lambda query: find_similar(index=knn_index, query=query, top_k=top_k)
    )

    # 2 : Gounded System + Human Prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a technical AI research assistant. Answer the user's question "
                "using ONLY the provided context chunks from research papers. "
                "Cite the source filename and page number for key claims. "
                "If the context does not contain enough information, say so clearly.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    # 3 Initialize the model
    llm = ChatOpenAI(model=model_name, temperature=0)

    # 4 LCEL Pipeline
    rag_chain = (
        {
            "context": retriever_runnable | RunnableLambda(format_chunks),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


if __name__ == "__main__":
    documents_path = get_all_document_paths()

    all_doc_chunks = []
    for doc_path in documents_path:
        all_doc_chunks.extend(
            chunk_document(document_path=doc_path, chunk_size=1500, chunk_overlap=200)
        )

    knn_index = create_knn_index(chunks=all_doc_chunks)
    rag_chain = build_rag_chain(knn_index=knn_index, top_k=5)

    query = "How does Self Attention Work?"
    answer = rag_chain.invoke(query)

    print(f"Question: {query}\n")
    print("Answer:\n")
    print(answer)
