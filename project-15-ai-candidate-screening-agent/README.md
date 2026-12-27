# 🧑‍💼 Project 15 — AI Candidate Screening Agent

![Level](https://img.shields.io/badge/Level-Intermediate-blue)
![Industry](https://img.shields.io/badge/Industry-HR%20%2F%20Recruitment-teal)
![Stack](https://img.shields.io/badge/Stack-LangGraph%20%7C%20OpenAI%20%7C%20Airtable%20%7C%20FastAPI-orange)

## 🧩 Business Problem
Recruiters spend 20–30% of their time manually reading CVs and scoring candidates against job descriptions. At volume — 200 applicants for a single role — this is unsustainable. A LangGraph multi-node agent automates the initial screening pass: parsing CVs, scoring against the JD, and writing structured results directly into the recruiter's Airtable base, so recruiters focus their time only on shortlisted candidates.

## 🎯 Project Objective
Build a LangGraph screening agent that:
- Accepts a job description and raw CV text
- Parses the CV into structured fields (name, skills, experience, education)
- Scores the candidate 1–10 against the JD with strengths, weaknesses, and a recommendation
- Writes results directly to Airtable for recruiter review
- Exposes a FastAPI endpoint for single and batch screening

> ⚠️ AI screening results must be reviewed by a human recruiter before any hiring decision. This tool assists — it does not decide.

## 🏗 System Architecture

```mermaid
graph TD
    A[POST /screen - JD + resume text] --> B[LangGraph StateGraph]
    B --> C[parse_resume node - GPT-4o extracts structured fields]
    C --> D[score_candidate node - GPT-4o scores 1-10 against JD]
    D --> E{Conditional: score >= threshold?}
    E -->|Yes| F[write_to_airtable node - create Airtable record]
    E -->|No| F
    F --> G[Return score, recommendation, airtable_record_id]
    G --> H[FastAPI response]
```

## 🛠 Tech Stack
| Layer | Tool |
|---|---|
| Agent Framework | LangGraph (StateGraph) |
| LLM | OpenAI GPT-4o |
| Output Store | Airtable (via REST API) |
| API | FastAPI + Uvicorn |
| Language | Python 3.10+ |

## 📁 Folder Structure
```
project-15-ai-candidate-screening-agent/
├── app/
│   ├── graph.py             # LangGraph StateGraph definition
│   ├── nodes.py             # parse_resume, score_candidate, write_to_airtable nodes
│   ├── airtable_client.py   # Airtable REST API wrapper
│   └── api.py               # FastAPI /screen endpoint
├── tests/
│   └── test_nodes.py
├── samples/
│   ├── sample_jd.txt                    # Example software engineer JD
│   └── sample_resumes/                  # 3 fictional candidate CVs as .txt
│       ├── alice_smith.txt
│       ├── bob_jones.txt
│       └── carol_chen.txt
├── .env.example
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone <your-repo-url>
cd project-15-ai-candidate-screening-agent
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # Add OPENAI_API_KEY, AIRTABLE_PAT, AIRTABLE_BASE_ID, AIRTABLE_TABLE_NAME
```

**Airtable setup:** Create a base with a table containing columns: `Name`, `Score` (number), `Recommendation` (single select: shortlist/hold/reject), `Strengths` (long text), `Weaknesses` (long text), `Submitted At` (date).

## 🚀 Usage
1. Start the API: `uvicorn app.api:app --reload --port 8000`
2. Screen a candidate:
```bash
curl -X POST http://localhost:8000/screen \
  -H "Content-Type: application/json" \
  -d '{"jd_text": "...", "resume_text": "...", "candidate_name": "Alice Smith"}'
```
3. Check your Airtable base — the result appears as a new record immediately

---

## Step-by-Step Implementation Guide

This guide walks you through building this project from scratch. Follow each step in order.

---

### Step 1: Project Setup

**1.1 — Create your project folder and virtual environment**

```bash
mkdir project-15-ai-candidate-screening-agent
cd project-15-ai-candidate-screening-agent
python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows
```

**1.2 — Create the folder structure**

```bash
mkdir app tests samples/sample_resumes
touch app/graph.py app/nodes.py app/airtable_client.py app/api.py
touch tests/test_nodes.py
touch requirements.txt .env.example .env
```

**1.3 — Install dependencies**

Add to `requirements.txt`:
```
langgraph>=0.1.0
langchain-openai>=0.1.0
openai>=1.30.0
fastapi>=0.110.0
uvicorn>=0.29.0
requests>=2.31.0
pydantic>=2.0.0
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
AIRTABLE_PAT=your-personal-access-token
AIRTABLE_BASE_ID=appXXXXXXXXXXXXXX
AIRTABLE_TABLE_NAME=Candidates
```

Get your Airtable Personal Access Token at [airtable.com/create/tokens](https://airtable.com/create/tokens) — grant `data.records:write` scope on your base.

---

### Step 2: Understand LangGraph

LangGraph is a library for building stateful, multi-step AI workflows as directed graphs. Instead of a single prompt that does everything, you define individual nodes (functions), connect them with edges, and pass a shared state object between them.

```
StateGraph:
  parse_resume ──► score_candidate ──► write_to_airtable ──► END
```

**Why LangGraph over a simple chain of function calls?**

If you wrote this as `result = write_to_airtable(score_candidate(parse_resume(input)))`, every function is tightly coupled — you can't test them independently, and adding a new step (e.g., a bias-detection check) means refactoring the entire call chain. LangGraph makes each node independently testable and the workflow explicitly inspectable. When something breaks, you know exactly which node failed.

---

### Step 3: Define the State and Graph (`app/graph.py`)

```python
"""graph.py — LangGraph StateGraph for candidate screening"""
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from nodes import parse_resume, score_candidate, write_to_airtable


class CandidateState(TypedDict):
    jd_text:            str
    resume_text:        str
    candidate_name:     str
    parsed_resume:      dict           # Output of parse_resume node
    score:              Optional[int]  # 1-10
    strengths:          list[str]
    weaknesses:         list[str]
    recommendation:     str            # "shortlist" | "hold" | "reject"
    airtable_record_id: Optional[str]


def build_screening_graph():
    g = StateGraph(CandidateState)
    g.add_node("parse_resume",      parse_resume)
    g.add_node("score_candidate",   score_candidate)
    g.add_node("write_to_airtable", write_to_airtable)
    g.set_entry_point("parse_resume")
    g.add_edge("parse_resume",      "score_candidate")
    g.add_edge("score_candidate",   "write_to_airtable")
    g.add_edge("write_to_airtable", END)
    return g.compile()
```

**Why `TypedDict` for state?** TypedDict gives you type hints and IDE autocomplete for every field in the state — you see exactly what's available in each node without reading other files. It also lets type checkers (like mypy) catch bugs where a node reads a field that doesn't exist.

**Why `Optional[int]` for score?** The score starts as `None` because it doesn't exist until `score_candidate` runs. TypedDict requires all fields to be declared upfront, and `Optional` signals that this field will be populated mid-workflow, not at the start.

---

### Step 4: Build the Nodes (`app/nodes.py`)

```python
"""nodes.py — Individual screening nodes"""
import json, os
from openai import OpenAI
from airtable_client import create_record
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def parse_resume(state: dict) -> dict:
    """Extract structured fields from raw resume text."""
    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": f"""Extract structured information from this CV.

CV Text:
{state["resume_text"]}

Return JSON:
{{"name":"...","skills":["..."],"experience_years":0,"education":"...","last_role":"..."}}"""}],
        temperature=0.0,
    )
    parsed = json.loads(resp.choices[0].message.content)
    return {"parsed_resume": parsed, "candidate_name": parsed.get("name", state["candidate_name"])}


def score_candidate(state: dict) -> dict:
    """Score the candidate against the job description."""
    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": f"""Score this candidate against the job description.

Job Description:
{state["jd_text"]}

Candidate Profile:
{json.dumps(state["parsed_resume"], indent=2)}

Score 1-10 (10 = perfect match). Return JSON:
{{"score":0,"strengths":["..."],"weaknesses":["..."],"recommendation":"shortlist|hold|reject",
"justification":"one paragraph"}}"""}],
        temperature=0.1,
    )
    result = json.loads(resp.choices[0].message.content)
    return {
        "score":          result["score"],
        "strengths":      result.get("strengths", []),
        "weaknesses":     result.get("weaknesses", []),
        "recommendation": result.get("recommendation", "hold"),
    }


def write_to_airtable(state: dict) -> dict:
    """Write screening result to Airtable."""
    record_id = create_record({
        "Name":           state["candidate_name"],
        "Score":          state["score"],
        "Recommendation": state["recommendation"].capitalize(),
        "Strengths":      "\n".join(state["strengths"]),
        "Weaknesses":     "\n".join(state["weaknesses"]),
    })
    return {"airtable_record_id": record_id}
```

**Why separate `parse_resume` and `score_candidate` into two nodes?** Parsing and scoring are different cognitive tasks — parsing extracts facts, scoring makes a judgment. Separating them means: (1) you can inspect the parsed resume before scoring to catch extraction errors; (2) you can re-run scoring with a different JD without re-parsing; (3) each node is testable in isolation with unit tests.

**Why `temperature=0.0` for parsing and `0.1` for scoring?** Parsing is purely extraction — there's one correct answer for someone's years of experience. Temperature 0.0 ensures consistency. Scoring involves judgment, and 0.1 allows very slight variation while keeping it largely deterministic.

**Why each node returns only the fields it changes?** LangGraph merges the returned dict into the existing state — nodes only need to return the keys they modified. `parse_resume` doesn't need to return `jd_text` because it didn't change it.

---

### Step 5: Build the Airtable Client (`app/airtable_client.py`)

```python
"""airtable_client.py — Airtable REST API wrapper"""
import os, requests
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

BASE_URL   = "https://api.airtable.com/v0"
PAT        = os.getenv("AIRTABLE_PAT")
BASE_ID    = os.getenv("AIRTABLE_BASE_ID")
TABLE_NAME = os.getenv("AIRTABLE_TABLE_NAME", "Candidates")


def create_record(fields: dict) -> str:
    """Create a new Airtable record and return its record ID."""
    fields["Submitted At"] = datetime.now().isoformat()
    response = requests.post(
        f"{BASE_URL}/{BASE_ID}/{TABLE_NAME}",
        headers={"Authorization": f"Bearer {PAT}", "Content-Type": "application/json"},
        json={"fields": fields},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["id"]
```

**Why a dedicated `airtable_client.py`?** The node `write_to_airtable` should not know about HTTP requests, authentication headers, or URL construction — those are Airtable implementation details. By separating them, you can swap Airtable for Notion, Google Sheets, or Greenhouse ATS by changing one file only. The node code stays unchanged.

**Why `response.raise_for_status()`?** If Airtable returns a 4xx or 5xx error (wrong column name, invalid token, etc.), `raise_for_status()` raises an exception immediately with the HTTP status code. Without it, the function returns `None` silently and the record ID is missing, causing a confusing failure later.

---

### Step 6: Build the FastAPI Endpoint (`app/api.py`)

```python
"""api.py — FastAPI /screen endpoint"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from graph import build_screening_graph

app   = FastAPI(title="AI Candidate Screening Agent")
graph = build_screening_graph()

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ScreenRequest(BaseModel):
    jd_text:        str
    resume_text:    str
    candidate_name: str = "Unknown"

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/screen")
def screen(req: ScreenRequest):
    result = graph.invoke({
        "jd_text":            req.jd_text,
        "resume_text":        req.resume_text,
        "candidate_name":     req.candidate_name,
        "parsed_resume":      {},
        "score":              None,
        "strengths":          [],
        "weaknesses":         [],
        "recommendation":     "",
        "airtable_record_id": None,
    })
    return {
        "candidate_name":     result["candidate_name"],
        "score":              result["score"],
        "recommendation":     result["recommendation"],
        "strengths":          result["strengths"],
        "weaknesses":         result["weaknesses"],
        "airtable_record_id": result["airtable_record_id"],
    }
```

**Why initialise all state fields upfront in the invoke call?** LangGraph requires the initial state to contain all keys declared in the TypedDict. Missing keys cause runtime errors. Initialising with sensible defaults (empty list, None) is the safe pattern.

---

### Step 7: Run and Test

```bash
# Start the API
uvicorn app.api:app --reload --port 8000

# Screen a candidate
curl -X POST http://localhost:8000/screen \
  -H "Content-Type: application/json" \
  -d "{\"jd_text\": \"$(cat samples/sample_jd.txt)\", \"resume_text\": \"$(cat samples/sample_resumes/alice_smith.txt)\", \"candidate_name\": \"Alice Smith\"}"
```

**Expected output:**
```json
{
  "candidate_name": "Alice Smith",
  "score": 8,
  "recommendation": "shortlist",
  "strengths": ["5 years Python experience", "FastAPI background"],
  "weaknesses": ["No Kubernetes experience"],
  "airtable_record_id": "recXXXXXXXXXXXXXX"
}
```

```bash
pytest tests/ -v
```

---

### Step 8: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| Airtable 422 Unprocessable Entity | Column name doesn't match Airtable base | Check your Airtable table column names exactly match the `fields` dict keys |
| `score` is always `None` | `score_candidate` node not updating state | Ensure node returns `{"score": result["score"]}` |
| `KeyError` in state | Node accessing a field before it's set | Check node execution order in graph definition |
| LangGraph `GraphRecursionError` | Infinite loop in graph | Check there are no circular edges — use END correctly |
| Airtable 403 Forbidden | PAT missing write scope | Regenerate token with `data.records:write` permission |
| `json.JSONDecodeError` in node | GPT response not valid JSON | Confirm `response_format={"type":"json_object"}` in both nodes |

---

## 📊 Evaluation Rubric
| Criteria | Meets | Exceeds |
|---|---|---|
| Functionality | Screens candidate end-to-end, record in Airtable | Handles batch CSV upload, configurable scoring criteria |
| Code Quality | Nodes separated, state typed | Each node independently unit-tested |
| Architecture | LangGraph StateGraph with 3 nodes | Bias-check node added, conditional edges |
| Documentation | README + Airtable setup guide | Demo video showing Airtable record creation live |
| Business Framing | Problem stated | Recruiter hours saved per 100 applications quantified |

## 🎤 Interview Talking Points
1. Why LangGraph instead of a sequential chain of function calls?
2. What does `TypedDict` give you over a plain dict for state management?
3. Why is `write_to_airtable` a separate node rather than part of `score_candidate`?
4. How would you add a bias-detection check to the workflow?
5. How would you scale this to screen 1,000 CVs overnight?

## ⏱ Time Estimate
| Mode | Time |
|---|---|
| Self-paced | 15–20 hours |
| Instructor-guided | 8–11 hours |

## 🚀 Bonus Extensions
- Add a bias-detection node that flags gender, age, or ethnicity language in scoring output
- Add batch screening endpoint that accepts a CSV of CVs and processes them concurrently
- Integrate Slack notifications — post to #recruiting when a candidate scores 8+ and is shortlisted
