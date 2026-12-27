# 🎓 Project 16 — Adaptive Quiz Generator

![Level](https://img.shields.io/badge/Level-Intermediate-blue)
![Industry](https://img.shields.io/badge/Industry-EdTech-yellow)
![Stack](https://img.shields.io/badge/Stack-OpenAI%20%7C%20FAISS%20%7C%20LangChain%20%7C%20Streamlit-orange)

## 🧩 Business Problem
Online learners disengage when quizzes are too easy (boring) or too hard (discouraging). Static quiz banks go stale and repeat questions. An adaptive system adjusts difficulty in real time based on the learner's running score and generates fresh questions grounded in course material using RAG — keeping every learner in the optimal challenge zone while ensuring content accuracy.

## 🎯 Project Objective
Build an adaptive quiz system that:
- Ingests a syllabus or textbook into a FAISS vector store
- Determines the current difficulty level from the learner's running score percentage
- Generates fresh, non-repeating multiple-choice questions at the right difficulty using GPT-4o
- Runs a complete adaptive quiz session in a Streamlit UI with real-time score tracking

## 🏗 System Architecture

```mermaid
graph TD
    A[Syllabus / Textbook TXT] --> B[ingest.py - TextLoader + RecursiveCharacterTextSplitter]
    B --> C[OpenAI text-embedding-3-small]
    C --> D[FAISS Vector Store - local]
    E[Learner starts quiz] --> F[get_difficulty - score percentage to Easy/Medium/Hard]
    F --> G[retrieve_context - FAISS similarity search for topic]
    G --> H[generate_question - GPT-4o with difficulty + context + avoid-repeat list]
    H --> I[QuizQuestion - Pydantic validated JSON]
    I --> J[Streamlit UI - radio buttons, submit, feedback]
    J --> K[Score updates - difficulty adjusts for next question]
```

## 🛠 Tech Stack
| Layer | Tool |
|---|---|
| LLM | OpenAI GPT-4o (question generation) |
| Embeddings | OpenAI text-embedding-3-small |
| Vector Store | FAISS (local syllabus index) |
| RAG Framework | LangChain similarity search |
| Validation | Pydantic (QuizQuestion schema) |
| Frontend | Streamlit |
| Language | Python 3.10+ |

## 📁 Folder Structure
```
project-16-adaptive-quiz-generator/
├── app/
│   ├── ingest.py        # Syllabus ingestion + FAISS index builder
│   ├── quiz_engine.py   # Difficulty logic, context retrieval, question generation
│   └── ui.py            # Streamlit adaptive quiz interface
├── tests/
│   └── test_quiz_engine.py
├── samples/
│   └── sample_syllabus.txt   # ML/AI course syllabus as sample content
├── vector_store/             # FAISS index (gitignored)
├── .env.example
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone <your-repo-url>
cd project-16-adaptive-quiz-generator
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # Add your OPENAI_API_KEY
```

## 🚀 Usage
1. Ingest your syllabus: `python app/ingest.py`
2. Launch the quiz: `streamlit run app/ui.py`
3. Select a topic and click "Next Question"
4. Submit your answer — the system reveals the explanation and adjusts difficulty
5. Complete 10 questions to see your final score

---

## Step-by-Step Implementation Guide

This guide walks you through building this project from scratch. Follow each step in order.

---

### Step 1: Project Setup

**1.1 — Create your project folder and virtual environment**

```bash
mkdir project-16-adaptive-quiz-generator
cd project-16-adaptive-quiz-generator
python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows
```

**1.2 — Create the folder structure**

```bash
mkdir app tests samples vector_store
touch app/ingest.py app/quiz_engine.py app/ui.py
touch tests/test_quiz_engine.py
touch requirements.txt .env.example .env
```

**1.3 — Install dependencies**

Add to `requirements.txt`:
```
langchain>=0.2.0
langchain-openai>=0.1.0
langchain-community>=0.2.0
faiss-cpu>=1.7.4
openai>=1.30.0
pydantic>=2.0.0
streamlit>=1.35.0
python-dotenv>=1.0.0
pytest>=8.0.0
```

```bash
pip install -r requirements.txt
```

**1.4 — Configure your API key**

`.env.example`:
```
OPENAI_API_KEY=sk-your-key-here
```

---

### Step 2: Understand the Adaptive Logic

The core idea is simple: **difficulty is a function of running score percentage.**

```
Score < 40%  → Easy   (build confidence)
Score 40-70% → Medium (appropriate challenge)
Score > 70%  → Hard   (push the learner)
```

This is a simplified version of adaptive testing. More sophisticated systems use Item Response Theory (IRT), but this heuristic is effective, easy to explain to learners, and easy to implement.

**Why adapt at all?** A quiz where all questions are Medium fails two groups: struggling learners (too hard → they quit) and advanced learners (too easy → they disengage). Adaptation keeps every learner in the "zone of proximal development" — challenging enough to learn, achievable enough to stay motivated.

---

### Step 3: Build the Syllabus Ingestion (`app/ingest.py`)

```python
"""
ingest.py — Ingests syllabus/textbook content and saves a FAISS index.
Usage: python app/ingest.py
"""
import os
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

SOURCE_PATH = "samples/sample_syllabus.txt"
INDEX_PATH  = "vector_store/quiz_content"
CHUNK_SIZE  = 800
CHUNK_OVERLAP = 100


def ingest():
    docs   = TextLoader(SOURCE_PATH).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks from syllabus")

    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs("vector_store", exist_ok=True)
    vectorstore.save_local(INDEX_PATH)
    print(f"FAISS index saved to {INDEX_PATH}")


if __name__ == "__main__":
    ingest()
```

**Why `CHUNK_SIZE = 800` for educational content?** Syllabus entries and textbook sections are naturally shorter than legal or clinical documents. An 800-character chunk maps well to a single concept (e.g., "what is gradient descent") — small enough to be specific, large enough to contain a complete explanation. Larger chunks would mix multiple concepts, making it harder to generate a focused question about one specific topic.

**Why save to FAISS?** Questions need to be generated at runtime as the learner interacts. Loading the FAISS index from disk is instant (milliseconds), while re-embedding the syllabus on every app start would take 10-20 seconds and cost API credits each time.

---

### Step 4: Build the Quiz Engine (`app/quiz_engine.py`)

```python
"""quiz_engine.py — Difficulty logic, context retrieval, and question generation"""
import json, os
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
client    = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
INDEX_PATH = "vector_store/quiz_content"

DIFFICULTY_THRESHOLDS = {
    "Easy":   (0,  40),
    "Medium": (40, 70),
    "Hard":   (70, 101),
}


class QuizQuestion(BaseModel):
    question:       str
    options:        list[str]      # ["A. ...", "B. ...", "C. ...", "D. ..."]
    correct_answer: str            # "A", "B", "C", or "D"
    explanation:    str
    difficulty:     str
    topic:          str


def get_difficulty(score_pct: float) -> str:
    for level, (low, high) in DIFFICULTY_THRESHOLDS.items():
        if low <= score_pct < high:
            return level
    return "Medium"


def retrieve_context(topic: str, k: int = 3) -> str:
    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    docs        = vectorstore.similarity_search(topic, k=k)
    return "\n\n".join(d.page_content for d in docs)


def generate_question(topic: str, difficulty: str, asked_questions: list[str]) -> QuizQuestion:
    context = retrieve_context(topic)
    avoid   = "\n".join(f"- {q}" for q in asked_questions[-5:]) if asked_questions else "None"

    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": f"""Generate a {difficulty} multiple-choice question
about "{topic}" based on the context below. Do NOT repeat these recent questions:
{avoid}

Context:
{context}

Return JSON:
{{"question":"...","options":["A. ...","B. ...","C. ...","D. ..."],
"correct_answer":"A|B|C|D","explanation":"...","difficulty":"{difficulty}","topic":"{topic}"}}"""}],
        temperature=0.7,
    )
    return QuizQuestion(**json.loads(resp.choices[0].message.content))
```

**Why `DIFFICULTY_THRESHOLDS` as a dict of tuples?** This makes the threshold structure explicit and easy to adjust. A product manager could change the Medium range from 40-70% to 35-75% by editing one line. It's more readable than nested if/else conditions.

**Why `QuizQuestion(BaseModel)`?** Pydantic validates the JSON from GPT-4o before it reaches the UI. If the model returns an unexpected format (e.g., `"options"` as a string instead of a list), Pydantic raises a `ValidationError` that you can catch and retry. Without validation, a malformed response would crash the UI with a confusing KeyError.

**Why `temperature=0.7` for question generation?** Higher temperature makes questions more varied and creative — the same topic produces different questions each session. Low temperature (0.0-0.1) would generate almost identical questions every time, defeating the purpose of a fresh quiz experience.

**Why pass only the last 5 asked questions as `avoid` list?** Passing the full question history would consume unnecessary tokens and eventually exceed context limits in long sessions. The last 5 questions is enough to prevent immediate repetition while keeping the prompt efficient.

**Why `retrieve_context` before `generate_question`?** Without context from the syllabus, GPT-4o generates questions from its training data — which may not match your course's specific content, terminology, or scope. RAG grounds the questions in your actual course material, ensuring questions are relevant to what students have studied.

---

### Step 5: Build the Adaptive Quiz UI (`app/ui.py`)

```python
"""ui.py — Streamlit adaptive quiz interface"""
import streamlit as st
from quiz_engine import generate_question, get_difficulty, QuizQuestion

TOPICS = [
    "Supervised Learning", "Unsupervised Learning", "Neural Networks",
    "Gradient Descent", "Overfitting and Regularisation",
    "Decision Trees", "Support Vector Machines", "Evaluation Metrics",
    "Feature Engineering", "Deep Learning",
]

st.set_page_config(page_title="Adaptive Quiz", page_icon="🎓", layout="centered")
st.title("🎓 Adaptive Quiz Generator")

# Session state initialisation
defaults = {"score": 0, "total": 0, "current_q": None,
            "answered": False, "selected": None, "history": []}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Score display
if st.session_state.total > 0:
    pct = st.session_state.score / st.session_state.total * 100
    col1, col2, col3 = st.columns(3)
    col1.metric("Score", f"{st.session_state.score}/{st.session_state.total}")
    col2.metric("Percentage", f"{pct:.0f}%")
    col3.metric("Difficulty", get_difficulty(pct))
else:
    pct = 50.0

topic = st.selectbox("Topic", TOPICS)

if st.button("Next Question", type="primary"):
    difficulty = get_difficulty(pct)
    asked      = [h["question"] for h in st.session_state.history]
    with st.spinner(f"Generating {difficulty} question on {topic}..."):
        try:
            q = generate_question(topic, difficulty, asked)
            st.session_state.current_q = q
            st.session_state.answered  = False
            st.session_state.selected  = None
        except Exception as e:
            st.error(f"Error generating question: {e}")

if st.session_state.current_q:
    q: QuizQuestion = st.session_state.current_q
    st.markdown(f"**[{q.difficulty}] {q.question}**")
    selected = st.radio("Choose your answer:", q.options, key=f"q_{st.session_state.total}")

    if st.button("Submit Answer") and not st.session_state.answered:
        chosen_letter = selected.split(".")[0].strip() if selected else ""
        correct       = chosen_letter == q.correct_answer
        st.session_state.answered  = True
        st.session_state.total    += 1
        if correct:
            st.session_state.score += 1
            st.success(f"✅ Correct! {q.explanation}")
        else:
            st.error(f"❌ Incorrect. The answer was {q.correct_answer}. {q.explanation}")
        st.session_state.history.append({"question": q.question, "correct": correct})

if st.session_state.total >= 10:
    st.balloons()
    st.markdown(f"### 🎉 Quiz Complete! Final score: {st.session_state.score}/10")
```

**Why `st.session_state` for everything?** Streamlit reruns the entire script on every interaction. Without `session_state`, variables reset to their initial values on every button click — the score would reset to 0 after answering the first question. `session_state` is a persistent dictionary that survives reruns within the same browser session.

**Why `key=f"q_{st.session_state.total}"` on the radio widget?** Streamlit caches widget state by key. If you use the same key for every question, the radio button remembers the previous answer when a new question loads. Using a unique key per question (based on total questions answered) forces Streamlit to create a fresh widget for each new question.

**Why `not st.session_state.answered` guard on Submit?** Without this guard, rapidly clicking "Submit Answer" multiple times would increment the score multiple times for one answer. The `answered` flag ensures each question is scored exactly once.

---

### Step 6: Run and Test

```bash
# Terminal 1 — ingest the syllabus first
python app/ingest.py

# Terminal 2 — launch the quiz
streamlit run app/ui.py
```

**Test the difficulty adaptation:**

| Scenario | Expected difficulty |
|---|---|
| First question (no history) | Medium (starts at 50%) |
| After answering 5/5 correctly (100%) | Hard |
| After answering 1/5 correctly (20%) | Easy |
| Steady 60% correct | Medium |

```bash
pytest tests/ -v
```

---

### Step 7: Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `FileNotFoundError: vector_store/quiz_content` | FAISS index not built | Run `python app/ingest.py` first |
| Questions always "Easy" | `pct` not calculated correctly | Check `pct = score / total * 100` — ensure both are floats |
| `ValidationError` on `QuizQuestion` | GPT returned wrong JSON structure | Add `try/except ValidationError` and retry with a new API call |
| Questions repeating | `asked_questions` list not being passed | Check `asked = [h["question"] for h in st.session_state.history]` |
| Score resets on button click | Not using `st.session_state` | Store all mutable values in `st.session_state` |
| `json.JSONDecodeError` | GPT returned non-JSON | Ensure `response_format={"type":"json_object"}` is set |

---

## 📊 Evaluation Rubric
| Criteria | Meets | Exceeds |
|---|---|---|
| Functionality | Generates questions, adapts difficulty, scores correctly | Avoids repeats, explanation shown for every answer |
| Code Quality | Engine and UI separated | Pydantic validation, typed functions |
| Architecture | FAISS + GPT-4o + session state | Difficulty thresholds configurable, RAG grounds questions |
| Documentation | README + setup guide | Demo GIF showing difficulty adaptation in action |
| Business Framing | Problem stated | Learner engagement improvement quantified |

## 🎤 Interview Talking Points
1. How does the difficulty adaptation algorithm work — what are its limitations?
2. Why use RAG to generate quiz questions rather than asking GPT-4o directly?
3. What does Pydantic validation protect against in this project?
4. Why does the `radio` widget need a unique key for each question?
5. How would you replace the score-based heuristic with Item Response Theory (IRT)?

## ⏱ Time Estimate
| Mode | Time |
|---|---|
| Self-paced | 12–16 hours |
| Instructor-guided | 6–9 hours |

## 🚀 Bonus Extensions
- Add IRT-based difficulty calibration for more statistically rigorous adaptive scoring
- Export quiz results as a PDF report with topic-by-topic performance breakdown
- Add a multi-topic mixed quiz mode where the system auto-selects topics the learner struggled with
