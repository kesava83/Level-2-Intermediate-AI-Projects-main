"""ingest.py — Ingest ICD-10 reference corpus into Pinecone"""
import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX", "icd10-codes")


def ingest_icd10(source: str = "samples/icd10_reference.txt"):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        pc.create_index(INDEX_NAME, dimension=1536,
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))

    docs     = TextLoader(source).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50,
                                             separators=["\n\n", "\n", ". "])
    chunks   = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    PineconeVectorStore.from_documents(chunks, embeddings, index_name=INDEX_NAME)
    print(f"Ingested {len(chunks)} ICD-10 reference chunks")


if __name__ == "__main__":
    ingest_icd10()
