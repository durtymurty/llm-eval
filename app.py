import streamlit as st
import ollama
import time
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="LLM Evaluator", layout="wide")
st.title("🧠 LLM Evaluation Dashboard")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

def semantic_score(answer, correct_answer):
    embeddings = embedding_model.encode([answer, correct_answer])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return round(float(score), 4)

def exact_match(answer, correct_answer):
    return correct_answer.lower() in answer.lower()

def evaluate(model_name, question, correct_answer):
    start = time.time()
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": question}]
    )
    latency = round(time.time() - start, 2)
    answer = response.message.content
    return {
        "Model": model_name,
        "Question": question,
        "Answer": answer,
        "Correct Answer": correct_answer,
        "Exact Match": exact_match(answer, correct_answer),
        "Semantic Score": semantic_score(answer, correct_answer),
        "Latency (s)": latency
    }

# Sidebar
st.sidebar.header("⚙️ Settings")
model = st.sidebar.selectbox("Select Model", ["llama3.2"])
st.sidebar.markdown("---")
st.sidebar.header("📝 Questions")

default_questions = """What is the capital of France? | Paris
What is 15 multiplied by 7? | 105
Who wrote Romeo and Juliet? | Shakespeare
What planet is closest to the sun? | Mercury
What is the boiling point of water in Celsius? | 100"""

questions_input = st.sidebar.text_area(
    "Format: Question | Correct Answer",
    value=default_questions,
    height=200
)

run = st.button("▶️ Run Evaluation", type="primary")

if run:
    questions = []
    for line in questions_input.strip().split("\n"):
        if "|" in line:
            q, a = line.split("|", 1)
            questions.append({"q": q.strip(), "a": a.strip()})

    if not questions:
        st.error("No valid questions found. Use format: Question | Answer")
    else:
        results = []
        progress = st.progress(0)
        status = st.empty()

        for i, item in enumerate(questions):
            status.text(f"Evaluating: {item['q']}")
            r = evaluate(model, item["q"], item["a"])
            results.append(r)
            progress.progress((i + 1) / len(questions))

        status.text("Done!")
        df = pd.DataFrame(results)

        # Summary metrics
        st.markdown("## 📊 Summary")
        col1, col2, col3 = st.columns(3)
        col1.metric("Exact Match Accuracy", f"{round(df['Exact Match'].mean()*100)}%")
        col2.metric("Avg Semantic Score", round(df['Semantic Score'].mean(), 4))
        col3.metric("Avg Latency", f"{round(df['Latency (s)'].mean(), 2)}s")

        # Charts
        st.markdown("## 📈 Scores per Question")
        chart_df = df[["Question", "Semantic Score", "Latency (s)"]].copy()
        chart_df["Question"] = chart_df["Question"].str[:30]
        st.bar_chart(chart_df.set_index("Question")["Semantic Score"])

        st.markdown("## ⏱️ Latency per Question")
        st.bar_chart(chart_df.set_index("Question")["Latency (s)"])

        # Full results table
        st.markdown("## 📋 Full Results")
        st.dataframe(df, use_container_width=True)