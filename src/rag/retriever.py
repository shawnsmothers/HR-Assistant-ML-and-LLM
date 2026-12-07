from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from src.config import VECTORSTORE_DIR


def load_policy_retriever(k: int = 4):
    vectorstore = FAISS.load_local(
        str(VECTORSTORE_DIR),
        OpenAIEmbeddings(),
        allow_dangerous_deserialization=True,
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def search_policy(query: str, k: int = 4) -> list[dict]:
    retriever = load_policy_retriever(k)
    docs = retriever.invoke(query)
    return [
        {"source": doc.metadata.get("source", "unknown"), "content": doc.page_content}
        for doc in docs
    ]
