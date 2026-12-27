"""kb_ingest.py — Ingest knowledge base into Pinecone"""
import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()
INDEX_NAME = os.getenv("PINECONE_INDEX", "support-kb")


def ingest_kb(source: str = "samples/sample_knowledge_base.txt"):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        pc.create_index(INDEX_NAME, dimension=1536,
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))

    docs     = TextLoader(source).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks   = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    PineconeVectorStore.from_documents(chunks, embeddings, index_name=INDEX_NAME)
    print(f"Ingested {len(chunks)} KB chunks into Pinecone")


if __name__ == "__main__":
    ingest_kb()
