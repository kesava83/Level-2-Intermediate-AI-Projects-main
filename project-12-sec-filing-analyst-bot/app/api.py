"""api.py — FastAPI with session-based chat"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from retriever import build_chain

app = FastAPI(title="SEC Filing Analyst Bot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# In-memory chain per session (for demo — use Redis in production)
chains: dict = {}

class ChatRequest(BaseModel):
    session_id: str
    question: str
    ticker_filter: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if req.session_id not in chains:
        chains[req.session_id] = build_chain(req.ticker_filter)
    chain  = chains[req.session_id]
    result = chain.invoke({"question": req.question})
    sources = list({
        f"{d.metadata.get('ticker','?')} {d.metadata.get('year','?')} {d.metadata.get('filing_type','?')}"
        for d in result.get("source_documents", [])
    })
    return ChatResponse(answer=result["answer"], sources=sources)

@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    chains.pop(session_id, None)
    return {"cleared": session_id}
