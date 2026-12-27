# 🏥 Project 17 — Medical Coding Automation Tool

![Level](https://img.shields.io/badge/Level-Intermediate-blue)
![Industry](https://img.shields.io/badge/Industry-Healthcare-red)
![Stack](https://img.shields.io/badge/Stack-OpenAI%20%7C%20Pinecone%20%7C%20FastAPI%20%7C%20Streamlit-orange)

## 🧩 Business Problem
Medical coders manually assign ICD-10 diagnostic codes to clinical notes — a slow, error-prone process that creates billing backlogs and revenue cycle delays. Hospitals process hundreds of notes per day; a single miscoding results in claim denials, delayed reimbursements, or regulatory penalties. AI-assisted code suggestion with confidence scores speeds the review cycle and reduces miscoding by giving certified coders a ranked shortlist to validate rather than starting from a blank slate.

## 🎯 Project Objective
Build a RAG-powered medical coding assistant that:
- Ingests an ICD-10 reference corpus into Pinecone
- Retrieves the most relevant codes semantically for any clinical note
- Passes retrieved codes + the clinical note to GPT-4o to suggest the top codes with confidence scores and reasoning
- Exposes a FastAPI endpoint and a Streamlit UI with colour-coded confidence indicators

> ⚠️ AI suggestions must be reviewed and confirmed by a certified medical coder (CPC) before use in billing or clinical documentation. This tool assists — it does not replace — professional medical coding judgment.

## 🏗 System Architecture

```mermaid
graph TD
    A[ICD-10 Reference Text] --> B[ingest.py - TextLoader]
    B --> C[RecursiveCharacterTextSplitter chunk_size=400 overlap=50]
    C --> D[OpenAI text-embedding-3-small]
    D --> E[Pinecone Vector Store - icd10-codes index]
    F[Clinical Note Input] --> G[coder.py - suggest_codes]
    G --> H[Embed clinical note + Pinecone similarity search top-8]
    H --> I[GPT-4o with CODING_PROMPT - JSON mode]
    I --> J[List of code, description, confidence, reasoning]
    J --> K[FastAPI /suggest-codes endpoint]
    K --> L[Streamlit UI - colour-coded by confidence]
```

## 🛠 Tech Stack
| Layer | Tool |
|---|---|
| LLM | OpenAI GPT-4o |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | Pinecone (icd10-codes index) |
| RAG Framework | LangChain + PineconeVectorStore |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Language | Python 3.10+ |

## 📁 Folder Structure
```
project-17-medical-coding-automation-tool/
├── app/
│   ├── ingest.py          # ICD-10 corpus ingestion into Pinecone
│   ├── coder.py           # RAG coding chain: retrieve codes + GPT-4o suggest
│   ├── api.py             # FastAPI /suggest-codes endpoint
│   └── ui.py              # Streamlit UI with confidence colour-coding
├── tests/
│   └── test_coder.py
├── samples/
│   └── icd10_reference.txt   # ICD-10 codes with descriptions (reference corpus)
├── .env.example
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone <your-repo-url>
cd project-17-medical-coding-automation-tool
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # Add OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX
```

## 🚀 Usage
1. Ingest ICD-10 reference: `python app/ingest.py`
2. Start the API: `uvicorn app.api:app --reload --port 8000`
3. Open the UI: `streamlit run app/ui.py`
4. Paste a clinical note — get colour-coded ICD-10 code suggestions

---

## Step-by-Step Implementation Guide

This guide walks you through building this project from scratch. Follow each step in order.

---

### Step 1: Project Setup

**1.1 — Create your project folder and virtual environment**

```bash
mkdir project-17-medical-coding-automation-tool
cd project-17-medical-coding-automation-tool
python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows
```

**1.2 — Create the folder structure**

```bash
mkdir app tests samples
touch app/ingest.py app/coder.py app/api.py app/ui.py
touch tests/test_coder.py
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

**1.4 — Configure credentials**

`.env.example`:
```
OPENAI_API_KEY=sk-your-key-here
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX=icd10-codes
```

---

### Step 2: Build the ICD-10 Ingestion (`app/ingest.py`)

```python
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
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=50,
        separators=["\n\n", "\n", ". "]
    )
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    PineconeVectorStore.from_documents(chunks, embeddings, index_name=INDEX_NAME)
    print(f"Ingested {len(chunks)} ICD-10 reference chunks")


if __name__ == "__main__":
    ingest_icd10()
```

**Why `chunk_size=400` for ICD-10 reference?** Each ICD-10 entry is compact — a code, description, and one or two clarifying sentences. Larger chunks (1,000 characters) would group many unrelated codes into one vector, making retrieval imprecise. At 400 characters, each chunk maps closely to a small cluster of related codes. When a clinical note mentions "chest pain," the retrieval returns chunks about cardiac codes specifically — not a mix of cardiac, respiratory, and digestive codes all blended together.

**Why `separators=["\n\n", "\n", ". "]`?** ICD-10 reference files use blank lines between code categories and single newlines between individual entries. Splitting on these first preserves the natural grouping — a code never gets separated from its description.

---

### Step 3: Build the Coding Chain (`app/coder.py`)

```python
"""coder.py — RAG medical coding chain"""
import json, os
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
INDEX_NAME = os.getenv("PINECONE_INDEX", "icd10-codes")

CODING_PROMPT = """You are a certified medical coder (CPC). Using the ICD-10 reference below,
suggest the most appropriate diagnostic codes for this clinical note.

ICD-10 Reference:
{reference}

Clinical Note:
{note}

Return ONLY valid JSON — a list of up to 5 code suggestions:
[{{"code":"X00.0","description":"...","confidence":0.0-1.0,"reasoning":"one sentence"}}]

Rules:
- Only suggest codes supported by the clinical note
- Order by confidence (highest first)
- Include the full ICD-10 code and official description
- Never invent codes not present in the reference"""


def suggest_codes(clinical_note: str, top_k: int = 8) -> list[dict]:
    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
    docs        = vectorstore.similarity_search(clinical_note, k=top_k)
    reference   = "\n".join(d.page_content for d in docs)

    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": CODING_PROMPT.format(
            reference=reference, note=clinical_note)}],
        temperature=0.1,
    )
    raw = json.loads(resp.choices[0].message.content)
    return raw if isinstance(raw, list) else raw.get("suggestions", [])
```

**Why use the clinical note itself as the search query?** The clinical note describes the patient's condition using natural language — "presenting with chest pain radiating to the left arm." The ICD-10 reference describes codes in similar clinical language — "acute myocardial infarction." Semantic search finds the matching codes by meaning, not exact keyword match. This is fundamentally different from traditional ICD-10 lookup tools that require the coder to know which keywords to search.

**Why `temperature=0.1` for coding?** Medical coding requires consistency — the same note must produce the same codes on every run. Temperature 0.0 is fully deterministic but occasionally produces degenerate outputs; 0.1 adds minimal variation while staying highly consistent. Any higher temperature risks different code sets on different runs of the same note — unacceptable in a billing audit context.

**Why confidence scores?** A coder reviewing suggestions needs to know where to focus attention. Confidence ≥ 80% → fast-track review (glance and confirm). Confidence < 60% → deep scrutiny needed. Without confidence scores, all suggestions look equally authoritative, which could lead a coder to trust borderline suggestions as much as clear-cut ones.

**Why `"Never invent codes not present in the reference"` in the prompt?** GPT-4o has memorised ICD-10 codes from training data and will happily suggest them even without retrieval. The prompt constraint forces it to only use the retrieved reference chunks — ensuring every suggestion is grounded in your ingested corpus. This is the key RAG guardrail.

---

### Step 4: Build the FastAPI Endpoint (`app/api.py`)

```python
"""api.py — FastAPI"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from coder import suggest_codes

app = FastAPI(title="Medical Coding Automation Tool")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class CodingRequest(BaseModel):
    clinical_note: str
    top_k: int = 8

@app.get("/health")
def health(): return {"status": "ok"}

@app.post("/suggest-codes")
def suggest(req: CodingRequest):
    if len(req.clinical_note.strip()) < 20:
        raise HTTPException(422, "Clinical note too short.")
    codes = suggest_codes(req.clinical_note, req.top_k)
    return {"suggestions": codes, "count": len(codes)}
```

**Why validate note length ≥ 20 characters?** A note shorter than 20 characters ("hi", "test") is clearly not a real clinical note — it would waste API credits and produce meaningless suggestions. The 422 status code (Unprocessable Entity) tells the caller exactly what's wrong, rather than returning confusing empty results.

---

### Step 5: Build the Streamlit UI (`app/ui.py`)

```python
"""ui.py — Streamlit coder review interface"""
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Medical Coding Tool", page_icon="🏥", layout="wide")
st.title("🏥 Medical Coding Automation Tool")
st.caption("AI-suggested ICD-10 codes for review and confirmation by a certified coder.")
st.warning("AI suggestions must be reviewed and confirmed by a certified medical coder before use.")

note = st.text_area("Clinical Note", height=200,
    placeholder="e.g. 58-year-old male presenting with chest pain radiating to left arm...")

if st.button("Suggest ICD-10 Codes", type="primary") and note:
    with st.spinner("Retrieving and analysing codes..."):
        try:
            resp = requests.post(f"{API_URL}/suggest-codes",
                                 json={"clinical_note": note}, timeout=30)
            resp.raise_for_status()
            suggestions = resp.json()["suggestions"]

            st.subheader(f"{len(suggestions)} Code Suggestions")
            for s in suggestions:
                conf   = s.get("confidence", 0)
                colour = "green" if conf >= 0.8 else "orange" if conf >= 0.6 else "red"
                with st.container():
                    col1, col2, col3 = st.columns([1, 4, 1])
                    col1.markdown(f"**`{s.get('code','?')}`**")
                    col2.write(s.get("description", ""))
                    col2.caption(s.get("reasoning", ""))
                    col3.markdown(f":{colour}[{conf*100:.0f}%]")
                    st.divider()
        except Exception as e:
            st.error(f"Error: {e}")
```

**Why colour-code by confidence threshold?** Green (≥80%), orange (≥60%), red (<60%) communicates actionability at a glance. A coder reviewing 20 suggestions can process high-confidence codes first and flag low-confidence ones for deeper review — without reading every confidence percentage individually. This is the same pattern used in clinical decision support tools where triage by urgency is standard.

---

### Step 6: Run and Test

```bash
# Terminal 1 — ingest ICD-10 reference once
python app/ingest.py

# Terminal 2 — start API
uvicorn app.api:app --reload --port 8000

# Terminal 3 — launch UI
streamlit run app/ui.py
```

**Test cases:**

| Clinical Note | Expected top code |
|---|---|
| "58-year-old with chest pain, anterior STEMI, ST elevation V1-V4" | I21.0 (Anterior STEMI) |
| "Patient with type 2 diabetes, elevated blood glucose" | E11.65 (T2DM with hyperglycaemia) |
| "Community-acquired pneumonia, right lower lobe consolidation" | J18.9 (Pneumonia, unspecified) |

```bash
pytest tests/ -v
```

---

### Step 7: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| No suggestions returned | Pinecone index empty | Run `python app/ingest.py` first |
| Confidence always 0 | JSON response is list not dict | Check `raw.get("suggestions", [])` fallback handles both formats |
| `422 Unprocessable Entity` | Note < 20 characters | Submit a real clinical note |
| Codes not in ICD-10 reference | GPT ignoring reference constraint | Strengthen prompt: add "STRICTLY" before "Only suggest codes" |
| Pinecone index not found | Wrong index name in env | Check `PINECONE_INDEX` matches Pinecone dashboard exactly |
| `openai.AuthenticationError` | Invalid API key | Verify `.env` has correct `OPENAI_API_KEY` |

---

## 📊 Evaluation Rubric
| Criteria | Meets | Exceeds |
|---|---|---|
| Functionality | Returns valid ICD-10 codes for 3 test notes | Confidence scores correlate with human coder assessment |
| Code Quality | Ingest, coder, API separated | Typed, tested, prompt justification documented |
| Architecture | Pinecone + GPT-4o + FastAPI | Confidence threshold logic, medical disclaimer prominent |
| Documentation | README + setup guide | Demo GIF + comparison to manual coding time |
| Business Framing | Problem stated | Billing error rate reduction quantified |

## 🎤 Interview Talking Points
1. Why chunk_size=400 for ICD-10 reference instead of 1,000?
2. Why use the clinical note as the search query for RAG retrieval?
3. What does "Never invent codes not present in the reference" prevent?
4. How does confidence scoring improve coder productivity?
5. How would you extend this to CPT procedural codes?

## ⏱ Time Estimate
| Mode | Time |
|---|---|
| Self-paced | 13–17 hours |
| Instructor-guided | 7–9 hours |

## 🚀 Bonus Extensions
- Add CPT procedural code suggestion as a second parallel RAG chain
- Add audit logging — record every coding request, suggestions, and coder approval to a database for compliance trails
- Add batch processing endpoint for CSV upload of multiple clinical notes
