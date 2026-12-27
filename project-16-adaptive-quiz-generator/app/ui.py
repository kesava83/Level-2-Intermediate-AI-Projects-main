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

# ── Session state init ─────────────────────────────────────
defaults = {"score": 0, "total": 0, "current_q": None,
            "answered": False, "selected": None, "history": []}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Score display ──────────────────────────────────────────
if st.session_state.total > 0:
    pct = st.session_state.score / st.session_state.total * 100
    col1, col2, col3 = st.columns(3)
    col1.metric("Score", f"{st.session_state.score}/{st.session_state.total}")
    col2.metric("Percentage", f"{pct:.0f}%")
    col3.metric("Difficulty", get_difficulty(pct))
else:
    pct = 50.0

topic = st.selectbox("Topic", TOPICS)

# ── Generate question ──────────────────────────────────────
if st.button("Next Question", type="primary"):
    difficulty = get_difficulty(pct)
    asked = [h["question"] for h in st.session_state.history]
    with st.spinner(f"Generating {difficulty} question on {topic}..."):
        try:
            q = generate_question(topic, difficulty, asked)
            st.session_state.current_q = q
            st.session_state.answered  = False
            st.session_state.selected  = None
        except Exception as e:
            st.error(f"Error generating question: {e}")

# ── Display question ───────────────────────────────────────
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
            st.success(f"Correct! {q.explanation}")
        else:
            st.error(f"Incorrect. The answer was {q.correct_answer}. {q.explanation}")
        st.session_state.history.append({"question": q.question, "correct": correct})

if st.session_state.total >= 10:
    st.balloons()
    st.markdown(f"### Quiz Complete! Final score: {st.session_state.score}/10")
