"""quiz_engine.py — Adaptive question generation"""
import json, os, random
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
INDEX_PATH = "vector_store/syllabus"

DIFFICULTY_THRESHOLDS = {
    "Easy":   (0,   60),    # score < 60%  → Easy
    "Medium": (60,  80),    # score 60-80% → Medium
    "Hard":   (80,  101),   # score >= 80% → Hard
}


class QuizQuestion(BaseModel):
    question: str
    options: list[str]        # Exactly 4 options: A, B, C, D
    correct_answer: str       # "A", "B", "C", or "D"
    explanation: str
    difficulty: str
    topic: str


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
        messages=[{"role": "user", "content": f"""Generate a {difficulty} multiple choice question
about "{topic}" based on the context below. Do NOT repeat these recent questions: {avoid}

Context:
{context}

Return JSON:
{{"question":"...","options":["A. ...","B. ...","C. ...","D. ..."],
"correct_answer":"A|B|C|D","explanation":"...","difficulty":"{difficulty}","topic":"{topic}"}}"""}],
        temperature=0.7,
    )
    return QuizQuestion(**json.loads(resp.choices[0].message.content))
