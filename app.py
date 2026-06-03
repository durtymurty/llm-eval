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

def llm_judge_score(question, answer, correct_answer):
    prompt = f"""You are an expert evaluator. Score the following answer on a scale of 0 to 1.

Question: {question}
Correct Answer: {correct_answer}
Model's Answer: {answer}

Rules:
- 1.0 = perfectly correct and concise
- 0.7 = correct but too verbose or slightly off
- 0.4 = partially correct
- 0.0 = completely wrong

Respond with ONLY a number between 0 and 1. Nothing else."""

    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        score = float(response.message.content.strip())
        return round(min(max(score, 0.0), 1.0), 4)
    except:
        return 0.0

def hallucination_score(question, answer):
    prompt = f"""You are a fact-checking expert. Analyze the following answer for hallucinations — statements that are fabricated, false, or not grounded in reality.

Question: {question}
Answer: {answer}

Respond with ONLY a number between 0 and 1:
- 0.0 = no hallucinations, everything stated is factual
- 0.5 = some questionable or unverifiable claims
- 1.0 = clear hallucinations or fabricated information

Respond with ONLY a number. Nothing else."""

    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}]
    )

    try:
        score = float(response.message.content.strip())
        return round(min(max(score, 0.0), 1.0), 4)
    except:
        return 0.0

def evaluate(model_name, question, correct_answer):
    start = time.time()
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": question}]
    )
    latency = round(time.time() - start, 2)
    answer = response.message.content

    judge = llm_judge_score(question, answer, correct_answer)
    hallucination = hallucination_score(question, answer)

    return {
        "Model": model_name,
        "Question": question,
        "Answer": answer,
        "Correct Answer": correct_answer,
        "Exact Match": exact_match(answer, correct_answer),
        "Semantic Score": semantic_score(answer, correct_answer),
        "LLM Judge Score": judge,
        "Hallucination Score": hallucination,
        "Latency (s)": latency
    }

# Sidebar
st.sidebar.header("⚙️ Settings")
models = st.sidebar.multiselect(
    "Select Models to Compare",
    ["llama3.2", "mistral"],
    default=["llama3.2", "mistral"]
)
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
    if not models:
        st.error("Please select at least one model.")
    else:
        questions = []
        for line in questions_input.strip().split("\n"):
            if "|" in line:
                q, a = line.split("|", 1)
                questions.append({"q": q.strip(), "a": a.strip()})

        if not questions:
            st.error("No valid questions found. Use format: Question | Answer")
        else:
            all_results = []
            total_steps = len(models) * len(questions)
            progress = st.progress(0)
            status = st.empty()
            step = 0

            for model in models:
                for item in questions:
                    status.text(f"Evaluating {model}: {item['q']}")
                    r = evaluate(model, item["q"], item["a"])
                    all_results.append(r)
                    step += 1
                    progress.progress(step / total_steps)

            status.text("Done!")
            df = pd.DataFrame(all_results)

            # Per-model summary comparison
            st.markdown("## 📊 Model Comparison Summary")
            summary = df.groupby("Model").agg(
                Exact_Match_Accuracy=("Exact Match", lambda x: f"{round(x.mean()*100)}%"),
                Avg_Semantic_Score=("Semantic Score", lambda x: round(x.mean(), 4)),
                Avg_Judge_Score=("LLM Judge Score", lambda x: round(x.mean(), 4)),
                Avg_Hallucination=("Hallucination Score", lambda x: round(x.mean(), 4)),
                Avg_Latency=("Latency (s)", lambda x: round(x.mean(), 2))
            ).reset_index()
            st.dataframe(summary, use_container_width=True)

            # Side by side metric charts
            st.markdown("## 🤖 LLM Judge Score by Model")
            judge_chart = df.groupby("Model")["LLM Judge Score"].mean()
            st.bar_chart(judge_chart)

            st.markdown("## 📈 Semantic Score by Model")
            semantic_chart = df.groupby("Model")["Semantic Score"].mean()
            st.bar_chart(semantic_chart)

            st.markdown("## 🚨 Hallucination Score by Model")
            halluc_chart = df.groupby("Model")["Hallucination Score"].mean()
            st.bar_chart(halluc_chart)

            st.markdown("## ⏱️ Avg Latency by Model")
            latency_chart = df.groupby("Model")["Latency (s)"].mean()
            st.bar_chart(latency_chart)

            # Per question breakdown
            st.markdown("## 📋 Full Results")
            for model in models:
                st.markdown(f"### {model}")
                model_df = df[df["Model"] == model][["Question", "Answer", "Exact Match", "Semantic Score", "LLM Judge Score", "Hallucination Score", "Latency (s)"]]
                st.dataframe(model_df, use_container_width=True)