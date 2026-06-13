import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = BASE_DIR / "backend"

sys.path.append(str(BACKEND_DIR))

from retriever import retrieve, classify_query


TEST_FILE = BASE_DIR / "evaluation" / "test_questions.json"


def evaluate():
    with open(TEST_FILE, "r") as f:
        tests = json.load(f)

    total = len(tests)
    category_correct = 0
    source_correct = 0

    print("\nHealthcare Knowledge Navigator - Retrieval Evaluation\n")

    for test in tests:
        question = test["question"]
        expected_category = test["expected_category"]
        expected_keywords = test["expected_source_keywords"]

        predicted_category = classify_query(question)
        results = retrieve(question, top_k=5)

        sources = [r["source"].lower() for r in results]

        category_match = predicted_category == expected_category

        source_match = any(
            keyword.lower() in source
            for source in sources
            for keyword in expected_keywords
        )

        if category_match:
            category_correct += 1

        if source_match:
            source_correct += 1

        print("=" * 80)
        print(f"Question: {question}")
        print(f"Expected Category: {expected_category}")
        print(f"Predicted Category: {predicted_category}")
        print(f"Category Match: {category_match}")
        print(f"Source Match: {source_match}")
        print("Top Sources:")

        for r in results[:3]:
            print(f"- {r['source']} | Page {r['page']} | {r['retrieval_type']}")

    print("\n" + "=" * 80)
    print("Final Evaluation Report")
    print("=" * 80)
    print(f"Total Questions: {total}")
    print(f"Category Accuracy: {category_correct}/{total} = {(category_correct / total) * 100:.2f}%")
    print(f"Source Match Accuracy: {source_correct}/{total} = {(source_correct / total) * 100:.2f}%")


if __name__ == "__main__":
    evaluate()