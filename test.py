import ollama
import time

def check_accuracy(answer, correct_answer):
    answer_lower = answer.lower()
    correct_lower = correct_answer.lower()
    return correct_lower in answer_lower

def evaluate_model(model_name, question, correct_answer):
    start_time = time.time()
    
    response = ollama.chat(
        model=model_name,
        messages=[
            {"role": "user", "content": question}
        ]
    )
    
    end_time = time.time()
    latency = round(end_time - start_time, 2)
    answer = response.message.content
    correct = check_accuracy(answer, correct_answer)
    
    print(f"Model: {model_name}")
    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Correct: {correct}")
    print(f"Latency: {latency} seconds")
    print("-" * 50)
    
    return {
        "model": model_name,
        "question": question,
        "answer": answer,
        "correct": correct,
        "latency": latency
    }

questions = [
    {"q": "What is the capital of France?", "a": "Paris"},
    {"q": "What is 15 multiplied by 7?", "a": "105"},
    {"q": "Who wrote Romeo and Juliet?", "a": "Shakespeare"},
    {"q": "What planet is closest to the sun?", "a": "Mercury"},
    {"q": "What is the boiling point of water in Celsius?", "a": "100"},
]

results = []
for item in questions:
    result = evaluate_model("llama3.2", item["q"], item["a"])
    results.append(result)

total = len(results)
correct = sum(1 for r in results if r["correct"])
avg_latency = round(sum(r["latency"] for r in results) / total, 2)

print(f"\n📊 RESULTS SUMMARY")
print(f"Accuracy: {correct}/{total} ({round(correct/total*100)}%)")
print(f"Average latency: {avg_latency} seconds")