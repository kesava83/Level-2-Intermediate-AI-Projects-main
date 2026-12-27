"""recommender.py — Two-stage semantic retrieval + LLM re-ranking"""
import json, os
from openai import OpenAI
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
INDEX_NAME = os.getenv("PINECONE_INDEX", "product-catalogue")

RERANK_PROMPT = """You are a smart product recommendation assistant.

A customer said: "{query}"
Additional context: "{context}"

From the products below, select the TOP 5 most relevant and rank them 1-5.
For each, write one sentence explaining why it matches the customer's need.

Products:
{products}

Return ONLY valid JSON:
[{{"rank":1,"product_id":"...","name":"...","reason":"..."}}, ...]"""


def get_query_embedding(text: str) -> list[float]:
    resp = client.embeddings.create(model="text-embedding-3-small", input=[text])
    return resp.data[0].embedding


def semantic_retrieve(query: str, top_k: int = 20, category_filter: str = None) -> list[dict]:
    pc    = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(INDEX_NAME)
    qvec  = get_query_embedding(query)
    filter_dict = {"category": category_filter} if category_filter else None
    results = index.query(vector=qvec, top_k=top_k, include_metadata=True, filter=filter_dict)
    return [
        {"product_id": m.id, "score": m.score, **m.metadata}
        for m in results.matches
    ]


def llm_rerank(query: str, context: str, candidates: list[dict]) -> list[dict]:
    products_text = "\n".join(
        f"ID:{c['product_id']} | {c['name']} (${c.get('price','?')}) | {c.get('description','')}"
        for c in candidates[:20]
    )
    prompt = RERANK_PROMPT.format(query=query, context=context, products=products_text)
    resp   = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    raw = json.loads(resp.choices[0].message.content)
    return raw if isinstance(raw, list) else raw.get("recommendations", [])


def recommend(query: str, context: str = "", category: str = None) -> list[dict]:
    candidates = semantic_retrieve(query, top_k=20, category_filter=category)
    if not candidates:
        return []
    ranked = llm_rerank(query, context, candidates)

    # Merge metadata back
    meta_map = {c["product_id"]: c for c in candidates}
    for item in ranked:
        item.update(meta_map.get(item.get("product_id", ""), {}))
    return ranked
