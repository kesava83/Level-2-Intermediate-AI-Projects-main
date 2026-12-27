"""ingest.py — Syllabus ingestion"""
import os, argparse
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

INDEX_PATH = "vector_store/syllabus"


def ingest(source: str):
    path = Path(source)
    if path.suffix == ".pdf":
        docs = PyMuPDFLoader(str(path)).load()
    else:
        docs = TextLoader(str(path)).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks   = splitter.split_documents(docs)

    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    vectorstore.save_local(INDEX_PATH)
    print(f"Index saved: {len(chunks)} chunks from {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="samples/sample_syllabus.txt")
    args = parser.parse_args()
    ingest(args.source)
