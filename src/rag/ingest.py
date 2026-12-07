from __future__ import annotations

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import POLICY_DIR, VECTORSTORE_DIR


def build_policy_vectorstore() -> None:
    loader = DirectoryLoader(str(POLICY_DIR), glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
    chunks = splitter.split_documents(documents)
    vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(VECTORSTORE_DIR))


if __name__ == "__main__":
    build_policy_vectorstore()
    print(f"Saved vectorstore to {VECTORSTORE_DIR}")
