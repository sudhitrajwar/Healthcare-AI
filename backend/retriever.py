import json
import re
from pathlib import Path
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = BASE_DIR / "vector_db"
BM25_PATH = VECTOR_DB_DIR / "bm25_chunks.json"

COLLECTION_NAME = "medical_guidelines"

model = SentenceTransformer("BAAI/bge-small-en-v1.5")


def classify_query(query):
    q = query.lower()

    if any(word in q for word in ["diabetes", "insulin", "glucose", "hba1c", "metformin"]):
        return "diabetes"

    if any(word in q for word in ["fever", "temperature", "viral", "infection"]):
        return "fever"

    if any(word in q for word in ["hypertension", "blood pressure", "bp"]):
        return "hypertension"

    if any(word in q for word in ["sepsis", "shock", "organ failure"]):
        return "sepsis"

    if any(word in q for word in ["vaccine", "prevention", "screening", "lifestyle"]):
        return "prevention"

    if any(word in q for word in ["infectious", "antibiotic", "bacteria", "virus"]):
        return "infectious"

    return "general"


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def load_bm25_chunks():
    with open(BM25_PATH, "r") as f:
        return json.load(f)


def bm25_search(query, top_k=5, category=None):
    chunks = load_bm25_chunks()

    if category and category != "general":
        filtered_chunks = [
            chunk for chunk in chunks
            if chunk.get("category") == category
        ]
    else:
        filtered_chunks = chunks

    if not filtered_chunks:
        filtered_chunks = chunks

    tokenized_corpus = [tokenize(chunk["text"]) for chunk in filtered_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    scores = bm25.get_scores(tokenize(query))

    ranked = sorted(
        zip(filtered_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for chunk, score in ranked[:top_k]:
        results.append({
            "score": float(score),
            "source": chunk["source"],
            "page": chunk["page"],
            "text": chunk["text"],
            "category": chunk.get("category", "general"),
            "retrieval_type": "bm25"
        })

    return results


def vector_search(query, top_k=5, category=None):
    client = QdrantClient(path=str(VECTOR_DB_DIR))

    query_vector = model.encode(query).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k * 2
    )

    chunks = []

    for point in results.points:
        payload_category = point.payload.get("category", "general")

        if category != "general" and payload_category != category:
            continue

        chunks.append({
            "score": point.score,
            "source": point.payload["source"],
            "page": point.payload["page"],
            "text": point.payload["text"],
            "category": payload_category,
            "retrieval_type": "vector"
        })

        if len(chunks) >= top_k:
            break

    client.close()
    return chunks


def retrieve(query, top_k=5):
    category = classify_query(query)

    vector_results = vector_search(query, top_k=top_k, category=category)
    bm25_results = bm25_search(query, top_k=top_k, category=category)

    combined = vector_results + bm25_results

    seen = set()
    final_results = []

    for chunk in combined:
        key = (chunk["source"], chunk["page"], chunk["text"][:120])

        if key not in seen:
            seen.add(key)
            final_results.append(chunk)

    return final_results


if __name__ == "__main__":
    query = "What is fever?"
    results = retrieve(query)

    print("Query Type:", classify_query(query))

    for i, result in enumerate(results, start=1):
        print("\n" + "=" * 80)
        print(f"Result {i}")
        print(f"Type: {result['retrieval_type']}")
        print(f"Category: {result['category']}")
        print(f"Score: {result['score']}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(result["text"][:700])