# 📈 Project 12 — SEC Filing Analyst Bot

![Level](https://img.shields.io/badge/Level-Intermediate-blue)
![Industry](https://img.shields.io/badge/Industry-Finance-green)
![Stack](https://img.shields.io/badge/Stack-LangChain%20%7C%20Pinecone%20%7C%20OpenAI%20%7C%20FastAPI-orange)

## 🧩 Business Problem
Financial analysts waste hours reading 10-K and 10-Q filings manually to extract risk factors, revenue figures, and forward guidance. A corpus of filings across multiple companies and years is unmanageable without a retrieval layer. Analysts ask follow-up questions ("what about the Q3 revenue breakdown?") — which means the system needs conversation memory, not just one-shot retrieval.

## 🎯 Project Objective
Build a conversational RAG system that:
- Ingests SEC filings (10-K, 10-Q) with company metadata (ticker, year, filing type)
- Stores them in Pinecone with metadata for filtering by ticker or year
- Supports multi-turn conversation with memory so follow-up questions work naturally
- Exposes a session-based chat API and a Streamlit chat interface

## 🏗 System Architecture

```mermaid
graph TD
    A[SEC Filing PDFs / TXTs] --> B[ingest.py - PyMuPDF + TextLoader]
    B --> C[RecursiveCharacterTextSplitter chunk_size=1000 overlap=150]
    C --> D[Attach metadata: ticker, year, filing_type]
    D --> E[OpenAI text-embedding-3-small]
    E --> F[Pinecone Vector Store - cloud, filterable]
    F --> G[ConversationalRetrievalChain]
    G --> H[ConversationBufferMemory - per session]
    H --> I[GPT-4o - answer with filing citation]
    I --> J[FastAPI /chat with session_id]
    J --> K[Streamlit Chat UI]
```

## 🛠 Tech Stack
| Layer | Tool |
|---|---|
| LLM | OpenAI GPT-4o |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | Pinecone (cloud, serverless) |
| RAG Framework | LangChain ConversationalRetrievalChain |
| Memory | LangChain ConversationBufferMemory |
| Document Loading | PyMuPDF (PDFs), TextLoader (TXT) |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Language | Python 3.10+ |

## 📁 Folder Structure
```
project-12-sec-filing-analyst-bot/
├── app/
│   ├── ingest.py          # Ingest filings into Pinecone with ticker/year metadata
│   ├── retriever.py       # ConversationalRetrievalChain with per-session memory
│   ├── api.py             # FastAPI session-based chat endpoints
│   └── ui.py              # Streamlit chat interface with ticker filter
├── tests/
│   └── test_ingest.py
├── samples/
│   └── sample_filings/    # 2 fictional 10-K filing excerpts as .txt
├── .env.example
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone <your-repo-url>
cd project-12-sec-filing-analyst-bot
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # Add OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX
```

## 🚀 Usage
1. Ingest a filing: `python app/ingest.py --source samples/sample_filings/ --ticker ACME --year 2023 --type 10-K`
2. Start the API: `uvicorn app.api:app --reload --port 8000`
3. Open the UI: `streamlit run app/ui.py`
4. Ask questions — use the ticker filter sidebar to scope to one company
5. Follow-up questions automatically use conversation history

---

## Step-by-Step Implementation Guide

This guide walks you through building this project from scratch. Follow each step in order.

---

### Step 1: Project Setup

**1.1 — Create your project folder and virtual environment**

```bash
mkdir project-12-sec-filing-analyst-bot
cd project-12-sec-filing-analyst-bot
python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows
```

**1.2 — Create the folder structure**

```bash
mkdir app tests samples/sample_filings
touch app/ingest.py app/retriever.py app/api.py app/ui.py
touch tests/test_ingest.py
touch requirements.txt .env.example .env
```

**1.3 — Install dependencies**

Add to `requirements.txt`:
```
langchain>=0.2.0
langchain-openai>=0.1.0
langchain-community>=0.2.0
langchain-pinecone>=0.1.0
pinecone-client>=3.0.0
pymupdf>=1.23.0
openai>=1.30.0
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

**1.4 — Configure API keys**

`.env.example`:
```
OPENAI_API_KEY=sk-your-key-here
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX=sec-filings
```

Get your Pinecone API key at [app.pinecone.io](https://app.pinecone.io) → Create index with dimension `1536`, metric `cosine`, serverless on AWS us-east-1.

---

### Step 2: Understand the Architecture

```
ingest.py     ← one-time setup: load filings, chunk, embed, upsert to Pinecone with metadata
retriever.py  ← builds ConversationalRetrievalChain per session with memory
api.py        ← FastAPI: one chain per session_id, stores chains in memory dict
ui.py         ← Streamlit chat UI: calls API, renders message history
```

**Why Pinecone instead of FAISS for this project?** Two reasons: (1) metadata filtering — Pinecone supports server-side filtering by `{ticker, year}` so you can scope retrieval to one company's filings without fetching everything and filtering client-side; (2) the corpus grows continuously as new filings are ingested, and Pinecone scales to millions of vectors without rebuilding an index.

---

### Step 3: Build the Ingestion Pipeline (`app/ingest.py`)

```python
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

    for chunk in chunks:
        chunk.metadata.update({"ticker": ticker.upper(), "year": year, "filing_type": filing_type})

    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = PineconeVectorStore.from_documents(chunks, embeddings, index_name=INDEX_NAME)
    print(f"Ingested {len(chunks)} chunks for {ticker} {year} {filing_type}")
```

**Why attach metadata to every chunk?** Metadata is the key differentiator from a simple FAISS index. By tagging every chunk with `{ticker: "ACME", year: "2023", filing_type: "10-K"}`, Pinecone can filter at query time: "only search chunks from ACME's 2023 10-K." Without metadata, a question about Apple's revenue would also search through Tesla and Microsoft filings, introducing noise.

**Why `ticker.upper()`?** Consistency. If you ingest with "aapl" and query with "AAPL", the filter won't match. Normalising to uppercase at ingest time ensures filters always work regardless of how the user typed the ticker.

**Why check if the index exists before creating?** The first call creates the index; subsequent calls would fail with a conflict error. The existence check makes `init_pinecone()` idempotent — safe to call every time without breaking.

---

### Step 4: Build the Conversational Chain (`app/retriever.py`)

```python
"""retriever.py — Conversational RAG chain with Pinecone"""
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX", "sec-filings")

SYSTEM_PROMPT = """You are a financial analyst assistant specialising in SEC filings.
Answer questions using ONLY the provided context from the filing documents.
Always mention the specific filing (ticker, year, type) your answer comes from.
If the context does not contain the answer, say so clearly — do not speculate."""


def build_chain(ticker_filter: str = None):
    embeddings    = OpenAIEmbeddings(model="text-embedding-3-small")
    search_kwargs = {"k": 6}
    if ticker_filter:
        search_kwargs["filter"] = {"ticker": ticker_filter.upper()}

    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
    retriever   = vectorstore.as_retriever(search_kwargs=search_kwargs)
    memory      = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True, output_key="answer"
    )
    llm = ChatOpenAI(model="gpt-4o", temperature=0.1)

    return ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=retriever, memory=memory,
        return_source_documents=True, verbose=False,
    )
```

**Why `ConversationalRetrievalChain` instead of `RetrievalQA`?** `RetrievalQA` is stateless — each question is independent. `ConversationalRetrievalChain` reformulates follow-up questions using conversation history before retrieval. If the user asks "What was revenue?" then "How does that compare to the year before?", the chain understands "that" refers to the previously mentioned revenue figure. Without this, the second question would retrieve irrelevant chunks because "How does that compare" has no standalone meaning.

**Why `ConversationBufferMemory(output_key="answer")`?** `ConversationalRetrievalChain` returns multiple keys (`answer` and `source_documents`). Memory needs to know which key is the actual response to store — specifying `output_key="answer"` prevents a `ValueError` about ambiguous outputs.

**Why `k=6` instead of `k=5`?** SEC filings are dense and a single concept (e.g., revenue) may span multiple sections. Retrieving 6 chunks gives slightly more coverage while staying well within GPT-4o's context window.

---

### Step 5: Build the Session-Based API (`app/api.py`)

```python
"""api.py — FastAPI with session-based chat"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from retriever import build_chain

app = FastAPI(title="SEC Filing Analyst Bot")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

chains: dict = {}   # session_id -> chain with memory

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
```

**Why a `chains` dict keyed by `session_id`?** Each `ConversationalRetrievalChain` contains its own `ConversationBufferMemory`. To maintain separate conversation histories for different users (or different analyst sessions), each session needs its own chain. The dict acts as a simple in-memory session store — in production you'd use Redis.

**Why `DELETE /session/{session_id}`?** When an analyst starts a new research topic, they shouldn't carry over memory from the previous conversation. The delete endpoint lets the UI's "New Conversation" button clear the server-side memory for that session, starting fresh.

**Why format sources as `ticker year filing_type`?** This is the most useful citation format for financial analysis — "ACME 2023 10-K" tells the analyst exactly which document to go back to, which is more actionable than a raw file path.

---

### Step 6: Build the Chat UI (`app/ui.py`)

```python
"""ui.py — Streamlit chat interface"""
import uuid, requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="SEC Filing Analyst", page_icon="📈", layout="wide")
st.title("📈 SEC Filing Analyst Bot")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Filters")
    ticker = st.text_input("Filter by ticker (optional)", placeholder="e.g. AAPL")
    if st.button("New Conversation"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("Sources: " + " | ".join(msg["sources"]))

if prompt := st.chat_input("Ask about the filings..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching filings..."):
            resp = requests.post(f"{API_URL}/chat", json={
                "session_id": st.session_state.session_id,
                "question": prompt,
                "ticker_filter": ticker or None,
            }, timeout=30)
            data = resp.json()
            st.markdown(data["answer"])
            if data["sources"]:
                st.caption("Sources: " + " | ".join(data["sources"]))
            st.session_state.messages.append({
                "role": "assistant", "content": data["answer"], "sources": data["sources"]
            })
```

**Why `uuid.uuid4()` for session_id?** UUIDs are guaranteed unique across all sessions without any server coordination. Each Streamlit page load gets a new UUID, creating a new independent session. If two analysts are using the tool simultaneously, their conversation histories don't mix.

**Why regenerate `session_id` on "New Conversation"?** Generating a new UUID effectively abandons the old chain (it stays in the dict but is never called again). The new UUID triggers `build_chain()` on the next request, starting with fresh memory.

---

### Step 7: Run and Test

```bash
# Terminal 1 — ingest a sample filing
python app/ingest.py --source samples/sample_filings/ --ticker ACME --year 2023 --type 10-K

# Terminal 2 — start the API
uvicorn app.api:app --reload --port 8000

# Terminal 3 — launch the UI
streamlit run app/ui.py
```

**Test conversation to try:**

| Turn | Question | Expected |
|---|---|---|
| 1 | "What were ACME's main risk factors?" | Answer from 10-K risk section, source cited |
| 2 | "Which of those risks is most critical?" | Follow-up understood — references same risk factors |
| 3 | "What about revenue?" | Switches topic, still stays in ACME context |

```bash
pytest tests/ -v
```

---

### Step 8: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `Pinecone index dimension mismatch` | Index created with wrong dimension | Delete and recreate index with dimension=1536 |
| Follow-up questions losing context | New session_id on each request | Ensure same `session_id` is sent across turns |
| Ticker filter returning no results | Ticker case mismatch | Check metadata was ingested with uppercase ticker |
| `PineconeApiException: 404` | Index name wrong | Check `PINECONE_INDEX` env var matches index name in Pinecone console |
| `ConversationalRetrievalChain` ValueError | Missing `output_key` | Add `output_key="answer"` to `ConversationBufferMemory` |
| Sources showing `?` | Metadata not attached at ingest | Re-run ingest with `--ticker`, `--year`, `--type` flags |

---

## 📊 Evaluation Rubric
| Criteria | Meets | Exceeds |
|---|---|---|
| Functionality | Answers filing questions with sources | Multi-turn follow-ups work naturally |
| Code Quality | Ingest and retrieval separated | Modular, typed, metadata strategy explained |
| Architecture | Pinecone + LangChain + session memory | Session cleanup endpoint, ticker filtering |
| Documentation | README + setup guide | Demo GIF + live Pinecone index |
| Business Framing | Problem stated | Analyst hours saved per filing season quantified |

## 🎤 Interview Talking Points
1. Why `ConversationalRetrievalChain` instead of `RetrievalQA` — what does memory enable?
2. Why Pinecone over FAISS for a multi-company filing corpus?
3. How does metadata filtering work at the Pinecone query level?
4. What would break if two users shared the same session_id?
5. How would you handle a filing corpus of 10,000 documents — what changes?

## ⏱ Time Estimate
| Mode | Time |
|---|---|
| Self-paced | 14–18 hours |
| Instructor-guided | 7–10 hours |

## 🚀 Bonus Extensions
- Add financial ratio extraction (P/E, debt-to-equity) as a structured output alongside the answer
- Integrate with SEC EDGAR API to auto-download real filings by ticker and year
- Add PDF page highlighting — show the exact passage retrieved, not just the source filename
