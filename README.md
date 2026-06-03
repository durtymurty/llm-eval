# LLM Evaluation Framework

A local, fully open-source framework for evaluating and comparing large language models using multiple scoring methods.

## Features

- **Exact Match Scoring** — checks if the correct answer appears in the model's response
- **Semantic Similarity Scoring** — uses sentence embeddings to measure meaning similarity
- **LLM-as-Judge Scoring** — uses an AI judge to rate answer quality (0–1)
- **Hallucination Detection** — flags fabricated or ungrounded statements
- **Multi-Model Comparison** — run the same questions across multiple models side by side
- **Live Dashboard** — interactive Streamlit UI with charts and full results table

## Models Supported

Any model available via [Ollama](https://ollama.com) — tested with `llama3.2` and `mistral`

## Tech Stack

- Python
- [Ollama](https://ollama.com) — local LLM inference
- [Sentence Transformers](https://www.sbert.net) — semantic embeddings
- [Streamlit](https://streamlit.io) — dashboard UI
- scikit-learn — cosine similarity scoring
- pandas — data processing

## Getting Started

### 1. Install Ollama
Download from [ollama.com](https://ollama.com) and pull the models you want:
```bash
ollama pull llama3.2
ollama pull mistral
```

### 2. Clone the repo
```bash
git clone https://github.com/durtymurty/llm-eval.git
cd llm-eval
```

### 3. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
```

### 4. Install dependencies
```bash
pip install ollama streamlit requests sentence-transformers
```

### 5. Run the dashboard
```bash
streamlit run app.py
```

## How It Works

Each question is evaluated with 4 metrics:

| Metric | Method |
|--------|--------|
| Exact Match | String contains correct answer |
| Semantic Score | Cosine similarity of sentence embeddings |
| LLM Judge Score | LLM rates answer quality 0–1 |
| Hallucination Score | LLM flags fabricated content 0–1 |

Results are aggregated per model and displayed as charts and a comparison table.