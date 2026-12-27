"""ingest.py — Ingest SEC filings into Pinecone with metadata"""
import os, argparse, hashlib
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 150
INDEX_NAME    = os.getenv("PINECONE_INDEX", "sec-filings")


def init_pinecone():
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        pc.create_index(INDEX_NAME, dimension=1536,
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    return pc


def ingest_filing(source_dir: str, ticker: str, year: str, filing_type: str):
    pc = init_pinecone()
    docs = []
    for path in Path(source_dir).rglob("*"):
        if path.suffix == ".pdf":
            docs.extend(PyMuPDFLoader(str(path)).load())
        elif path.suffix == ".txt":
            docs.extend(TextLoader(str(path)).load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks   = splitter.split_documents(docs)

    # Attach metadata to every chunk
    for chunk in chunks:
        chunk.metadata.update({"ticker": ticker.upper(), "year": year, "filing_type": filing_type})

    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = PineconeVectorStore.from_documents(chunks, embeddings, index_name=INDEX_NAME)
    print(f"Ingested {len(chunks)} chunks for {ticker} {year} {filing_type}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",  required=True)
    parser.add_argument("--ticker",  required=True)
    parser.add_argument("--year",    required=True)
    parser.add_argument("--type",    default="10-K")
    args = parser.parse_args()
    ingest_filing(args.source, args.ticker, args.year, args.type)
