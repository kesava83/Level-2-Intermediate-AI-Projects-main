"""ingest.py — Build LlamaIndex FAISS index from legal documents"""
import os, argparse
from pathlib import Path
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
import faiss
from dotenv import load_dotenv

load_dotenv()

INDEX_DIR  = "vector_store/legal"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def build_index(source_dir: str):
    os.makedirs(INDEX_DIR, exist_ok=True)

    # Configure embedding model
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    # Load documents
    documents = SimpleDirectoryReader(source_dir, recursive=True).load_data()
    print(f"Loaded {len(documents)} documents")

    # Build FAISS index
    faiss_index = faiss.IndexFlatL2(1536)
    vector_store  = FaissVectorStore(faiss_index=faiss_index)
    storage_ctx   = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(documents, storage_context=storage_ctx, show_progress=True)
    index.storage_context.persist(INDEX_DIR)
    print(f"Index saved to {INDEX_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="samples/case_law/")
    args = parser.parse_args()
    build_index(args.source)
