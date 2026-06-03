import ollama
import time
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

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

    exact = exact_match(answer, correct_answer)
    semantic = semantic_score(answer, correct_answer)

    return {
        "model": model_name,
        "question": question,
        "answer": answer,
        "correct_answer": correct_answer,
        "exact_match": exact,
        "semantic_score": semantic,
        "latency": latency
    }

questions = [
    {"q": "What is the capital of France?", "a": "Paris"},
    {"q": "What is 15 multiplied by 7?", "a": "105"},
    {"q": "Who wrote Romeo and Juliet?", "a": "Shakespeare"},
    {"q": "What planet is closest to the sun?", "a": "Mercury"},
    {"q": "What is the boiling point of water in Celsius?", "a": "100"},
]

print("Running evaluation...\n")
results = []
for item in questions:
    r = evaluate("llama3.2", item["q"], item["a"])
    results.append(r)
    print(f"Q: {r['question']}")
    print(f"A: {r['answer'][:80]}...")
    print(f"Exact Match: {r['exact_match']} | Semantic Score: {r['semantic_score']} | Latency: {r['latency']}s")
    print("-" * 60)

total = len(results)
exact_acc = sum(1 for r in results if r["exact_match"]) / total
avg_semantic = round(sum(r["semantic_score"] for r in results) / total, 4)
avg_latency = round(sum(r["latency"] for r in results) / total, 2)

print(f"\n📊 FINAL SUMMARY")
print(f"Exact Match Accuracy : {round(exact_acc*100)}%")
print(f"Avg Semantic Score   : {avg_semantic}")
print(f"Avg Latency          : {avg_latency}s")