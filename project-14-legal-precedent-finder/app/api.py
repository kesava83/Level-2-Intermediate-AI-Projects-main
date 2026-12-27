"""api.py — FastAPI endpoints"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from query_engine import build_query_engine

app = FastAPI(title="Legal Precedent Finder")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

engine = None

@app.on_event("startup")
def load_engine():
    global engine
    try:
        engine = build_query_engine()
    except Exception as e:
        print(f"Could not load index: {e}. Run ingest.py first.")

class LegalQuery(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"status": "ok", "index_loaded": engine is not None}

@app.post("/search")
def legal_search(req: LegalQuery):
    if not engine:
        raise HTTPException(503, "Index not loaded. Run app/ingest.py first.")
    response = engine.query(req.question)
    sources  = [n.node.get_content()[:200] for n in response.source_nodes]
    return {"answer": str(response), "sources": sources}
