# 🛒 Project 13 — Intelligent Product Recommendation Engine

![Level](https://img.shields.io/badge/Level-Intermediate-blue)
![Industry](https://img.shields.io/badge/Industry-E--Commerce-purple)
![Stack](https://img.shields.io/badge/Stack-OpenAI%20%7C%20Pinecone%20%7C%20FastAPI%20%7C%20Streamlit-orange)

## 🧩 Business Problem
E-commerce shoppers describe what they want in natural language ("something waterproof for hiking under £100") but keyword search returns irrelevant results — it matches words, not intent. Semantic search over product embeddings retrieves candidates by meaning, and a second-stage LLM re-ranking step personalises results to the customer's exact context, turning vague queries into precise recommendations.

## 🎯 Project Objective
Build a two-stage recommendation engine that:
- Embeds a product catalogue (name, category, description, tags) into Pinecone
- Retrieves top-20 semantically similar products for any natural language query
- Uses GPT-4o to re-rank the top-20 down to the top-5 with personalised reasoning
- Exposes a FastAPI endpoint and a Streamlit product-browsing UI

## 🏗 System Architecture

```mermaid
graph TD
    A[Product Catalogue CSV] --> B[catalogue_ingest.py]
    B --> C[Build embed_text: name + category + description + tags]
    C --> D[OpenAI text-embedding-3-small - batch 50]
    D --> E[Pinecone Upsert - with price, rating, category metadata]
    F[User Query: natural language] --> G[Get query embedding]
    G --> H[Pinecone top-20 similarity search - optional category filter]
    H --> I[GPT-4o LLM Re-ranker - top-5 with reasons]
    I --> J[FastAPI /recommend endpoint]
    J --> K[Streamlit UI - ranked results with reasoning]
```

## 🛠 Tech Stack
| Layer | Tool |
|---|---|
| LLM | OpenAI GPT-4o (re-ranking) |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | Pinecone (product catalogue) |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Data | pandas (CSV loading) |
| Language | Python 3.10+ |

## 📁 Folder Structure
```
project-13-intelligent-product-recommendation-engine/
├── app/
│   ├── catalogue_ingest.py   # Embed products and upsert to Pinecone
│   ├── recommender.py        # Two-stage: semantic retrieve + LLM re-rank
│   ├── api.py                # FastAPI /recommend endpoint
│   └── ui.py                 # Streamlit product discovery UI
├── tests/
│   └── test_recommender.py
├── samples/
│   └── sample_catalogue.csv  # 20 fictional products with name, category, description, tags, price, rating
├── .env.example
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone <your-repo-url>
cd project-13-intelligent-product-recommendation-engine
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # Add OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX
```

## 🚀 Usage
1. Ingest the product catalogue: `python app/catalogue_ingest.py --csv samples/sample_catalogue.csv`
2. Start the API: `uvicorn app.api:app --reload --port 8000`
3. Open the UI: `streamlit run app/ui.py`
4. Type what you're looking for in natural language
5. See ranked results with AI-generated reasons for each recommendation

---

## Step-by-Step Implementation Guide

This guide walks you through building this project from scratch. Follow each step in order.

---

### Step 1: Project Setup

**1.1 — Create your project folder and virtual environment**

```bash
mkdir project-13-intelligent-product-recommendation-engine
cd project-13-intelligent-product-recommendation-engine
python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows
```

**1.2 — Create the folder structure**

```bash
mkdir app tests samples
touch app/catalogue_ingest.py app/recommender.py app/api.py app/ui.py
touch tests/test_recommender.py
touch requirements.txt .env.example .env
```

**1.3 — Install dependencies**

Add to `requirements.txt`:
```
openai>=1.30.0
pinecone-client>=3.0.0
pandas>=2.0.0
fastapi>=0.110.0
uvicorn>=0.29.0
streamlit>=1.35.0
requests>=2.31.0
python-dotenv>=1.0.0
pytest>=8.0.0
```

```bash
pip install -r requirements.txt
```

**1.4 — Prepare your sample catalogue CSV**

`samples/sample_catalogue.csv` should have columns:
```
product_id,name,category,description,tags,price,rating
```

---

### Step 2: Understand the Two-Stage Pipeline

```
Stage 1 — Semantic Retrieval (FAST):
  User query → embed → Pinecone similarity search → top-20 candidates

Stage 2 — LLM Re-ranking (SMART):
  top-20 candidates + user query + context → GPT-4o → top-5 with reasoning
```

**Why two stages instead of just asking GPT-4o directly?** You can't feed GPT-4o your entire catalogue of 10,000 products — that would exceed the context window and cost a fortune. Instead, use fast vector search to narrow to 20 candidates, then use GPT-4o to intelligently pick the best 5. You get the scale of vector search and the intelligence of an LLM — neither alone is sufficient.

---

### Step 3: Build the Catalogue Ingestion (`app/catalogue_ingest.py`)

```python
"""catalogue_ingest.py — Embed and upsert product catalogue to Pinecone"""
import os, argparse
import pandas as pd
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
INDEX_NAME = os.getenv("PINECONE_INDEX", "product-catalogue")
BATCH_SIZE = 50


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [r.embedding for r in response.data]


def ingest_catalogue(csv_path: str):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        pc.create_index(INDEX_NAME, dimension=1536,
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    index = pc.Index(INDEX_NAME)

    df = pd.read_csv(csv_path)
    df["embed_text"] = (
        df["name"] + ". " + df["category"] + ". " +
        df["description"] + ". Tags: " + df["tags"].fillna("")
    )

    for start in range(0, len(df), BATCH_SIZE):
        batch      = df.iloc[start:start + BATCH_SIZE]
        texts      = batch["embed_text"].tolist()
        embeddings = embed_texts(texts)

        vectors = []
        for i, (_, row) in enumerate(batch.iterrows()):
            vectors.append({
                "id":     str(row["product_id"]),
                "values": embeddings[i],
                "metadata": {
                    "name":        row["name"],
                    "category":    row["category"],
                    "price":       float(row["price"]),
                    "rating":      float(row.get("rating", 4.0)),
                    "description": row["description"][:500],
                    "tags":        row.get("tags", ""),
                }
            })
        index.upsert(vectors=vectors)
        print(f"Upserted batch {start}–{start + len(batch)}")

    print(f"Ingestion complete. {len(df)} products in index.")
```

**Why build `embed_text` by concatenating name + category + description + tags?** The embedding model produces a vector for the entire text — longer, richer text produces a more informative vector. If you only embedded the product name, "Trail Runner X" and "Waterproof Hiking Boot" would embed similarly (both are footwear words), but adding descriptions and tags separates them meaningfully. The embedding captures the semantic "shape" of each product.

**Why batch in groups of 50?** The OpenAI embeddings API has rate limits (tokens per minute and requests per minute). Batching 50 texts per API call is far more efficient than 50 separate calls, while staying well within input limits. For a 1,000-product catalogue, that's 20 API calls instead of 1,000.

**Why store metadata in Pinecone?** When Pinecone returns matching vectors, you need to display product information — name, price, rating, description. Rather than a second database lookup, Pinecone stores this metadata alongside the vector and returns it with every query result. The description is truncated to 500 characters because Pinecone has a metadata size limit per vector.

---

### Step 4: Build the Two-Stage Recommender (`app/recommender.py`)

```python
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
[{{"rank":1,"product_id":"...","name":"...","reason":"..."}}]"""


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
        f"ID:{p['product_id']} | {p['name']} | £{p.get('price','?')} | "
        f"Rating:{p.get('rating','?')} | {p.get('description','')[:200]}"
        for p in candidates
    )
    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": RERANK_PROMPT.format(
            query=query, context=context, products=products_text
        )}],
        temperature=0.3,
    )
    raw = json.loads(resp.choices[0].message.content)
    ranked = raw if isinstance(raw, list) else raw.get("recommendations", [])

    candidate_map = {p["product_id"]: p for p in candidates}
    return [
        {**candidate_map.get(r["product_id"], {}), "rank": r["rank"], "reason": r["reason"]}
        for r in ranked if r["product_id"] in candidate_map
    ]


def recommend(query: str, context: str = "", category: str = None) -> list[dict]:
    candidates = semantic_retrieve(query, top_k=20, category_filter=category)
    if not candidates:
        return []
    return llm_rerank(query, context, candidates)
```

**Why `top_k=20` for retrieval then re-rank to 5?** If you only retrieved 5 vectors, you might miss good candidates that are lexically distant but contextually perfect. 20 gives the LLM enough variety to find the best 5. Going higher (e.g., 50) adds cost and latency with diminishing returns.

**Why `temperature=0.3` for re-ranking (not 0.1)?** A small amount of temperature allows the LLM to be slightly creative in its reasoning sentences — making them feel natural rather than robotic. It's still low enough to be consistent, but high enough to avoid formulaic outputs like "This product matches because it matches your query."

**Why `response_format={"type": "json_object"}`?** Without this, GPT-4o might wrap the JSON in markdown code fences (```json ... ```) or add a preamble sentence. Forcing JSON mode guarantees `json.loads()` works without string manipulation.

**Why merge candidate metadata with re-rank results?** The LLM only returns `{rank, product_id, name, reason}` — not price, rating, or full description (to keep the output compact). The `candidate_map` lookup adds the full product details back, so the API response includes everything the UI needs.

---

### Step 5: Build the API and UI

**`app/api.py`:**
```python
"""api.py — FastAPI"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from recommender import recommend

app = FastAPI(title="Product Recommendation Engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class RecommendRequest(BaseModel):
    query: str
    context: str = ""
    category: Optional[str] = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/recommend")
def get_recommendations(req: RecommendRequest):
    results = recommend(req.query, req.context, req.category)
    return {"recommendations": results, "count": len(results)}
```

**Why accept a separate `context` field alongside `query`?** The query is what the user typed ("waterproof hiking boots"). Context is additional information that helps personalisation: "customer previously bought trail running gear" or "budget is under £80". Separating them keeps the search embedding clean (embed the query) while passing context to GPT-4o for intelligent re-ranking.

---

### Step 6: Run and Test

```bash
# Terminal 1 — ingest the catalogue
python app/catalogue_ingest.py --csv samples/sample_catalogue.csv

# Terminal 2 — start the API
uvicorn app.api:app --reload --port 8000

# Terminal 3 — launch the UI
streamlit run app/ui.py
```

**Test queries:**

| Query | Expected top result type |
|---|---|
| "waterproof boots for hiking" | Hiking/outdoor footwear |
| "gift for someone who loves cooking" | Kitchen/cookware products |
| "budget laptop stand under £30" | Desk accessories |

```bash
pytest tests/ -v
```

---

### Step 7: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| Empty recommendations | Pinecone index has no data | Run `catalogue_ingest.py` first |
| `KeyError: product_id` in re-rank | LLM returned unknown product_id | Add guard: `if r["product_id"] in candidate_map` |
| Category filter returns nothing | Category string doesn't match metadata | Check exact category values used at ingest time |
| `json.JSONDecodeError` | LLM didn't return JSON | Ensure `response_format={"type":"json_object"}` is set |
| Slow responses | Re-ranking 20 products is expensive | Reduce top_k to 10 for faster responses |
| Pinecone `dimension mismatch` | Index created with wrong dimension | Delete and recreate with dimension=1536 |

---

## 📊 Evaluation Rubric
| Criteria | Meets | Exceeds |
|---|---|---|
| Functionality | Returns 5 ranked results with reasons | Category filter works, handles empty results |
| Code Quality | Two-stage pipeline separated | Typed functions, batch embedding, error handling |
| Architecture | Pinecone + LLM re-rank + FastAPI | Metadata-rich vectors, candidate map merge |
| Documentation | README + setup guide | Demo GIF + live hosted demo |
| Business Framing | Problem stated | Conversion rate improvement quantified |

## 🎤 Interview Talking Points
1. Why two stages — semantic retrieval then LLM re-ranking — instead of LLM alone?
2. What information did you pack into the embedding text, and why?
3. How does Pinecone metadata filtering work at query time?
4. What would you do if the LLM re-ranks incorrectly or returns a product_id that doesn't exist?
5. How would this architecture change for a catalogue of 1 million products?

## ⏱ Time Estimate
| Mode | Time |
|---|---|
| Self-paced | 14–18 hours |
| Instructor-guided | 7–10 hours |

## 🚀 Bonus Extensions
- Add user purchase history personalisation (pass last 3 purchased products as context)
- A/B test semantic search vs keyword search — measure click-through rate difference
- Add price-range and minimum-rating filters using Pinecone metadata filters
