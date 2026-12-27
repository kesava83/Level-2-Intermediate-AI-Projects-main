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
