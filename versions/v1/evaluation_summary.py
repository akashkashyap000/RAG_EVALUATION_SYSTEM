import json
from statistics import mean

with open("evaluated_results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file if line.strip()]

metrics = ["answer_relevancy", "faithfulness", "context_relevancy", "correctness"]
threshold = 0.7

print("\n================ RAG Evaluation Summary ===========\n")

for metric in metrics:
    scores = [r[metric] for r in results if r.get(metric) is not None]
    print(metric.replace("_", " ").title())

    if not scores:
        print("No scores available\n")
        continue

    passed = sum(score >= threshold for score in scores)

    print(f"Average Score: {mean(scores):.2f}")
    print(f"Passed       : {passed}/{len(scores)}")
    print(f"Failed       : {len(scores) - passed}/{len(scores)}")
    print(f"Pass Rate    : {passed / len(scores) * 100:.1f}%")
    print(f"Missing      : {len(results) - len(scores)}/{len(results)}")
    print()

    