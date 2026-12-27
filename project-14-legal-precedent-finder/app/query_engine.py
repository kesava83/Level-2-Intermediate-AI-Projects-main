"""query_engine.py — LlamaIndex query engine with Claude"""
import os
from llama_index.core import VectorStoreIndex, StorageContext, Settings, load_index_from_storage
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.anthropic import Anthropic
import faiss
from dotenv import load_dotenv

load_dotenv()

INDEX_DIR = "vector_store/legal"

LEGAL_PROMPT = """
You are an expert legal research assistant. Answer the following legal question using ONLY
the case law and statutes in the provided context.

Structure your response as follows:
**Relevant Precedents:** List each relevant case with case name, jurisdiction, and how it applies.
**Relevant Statutes:** List any relevant statutory provisions cited.
**Summary:** A plain-English explanation of how the law applies to this question.
**Caveats:** Note any jurisdictional limitations or areas where legal advice should be sought.

Context: {context_str}
Question: {query_str}
"""


def build_query_engine(similarity_top_k: int = 5):
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
    Settings.llm = Anthropic(model="claude-3-5-sonnet-20241022", max_tokens=2000)

    faiss_index  = faiss.IndexFlatL2(1536)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_ctx  = StorageContext.from_defaults(
        vector_store=vector_store, persist_dir=INDEX_DIR
    )
    index        = load_index_from_storage(storage_ctx)
    return index.as_query_engine(similarity_top_k=similarity_top_k)
