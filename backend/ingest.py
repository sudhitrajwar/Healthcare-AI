from pathlib import Path
import fitz
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import uuid
import json

BASE_DIR = Path(__file__).resolve().parent.parent

PDF_DIR = BASE_DIR / "data" / "guidelines"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
BM25_PATH = VECTOR_DB_DIR / "bm25_chunks.json"

COLLECTION_NAME = "medical_guidelines"

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

client = QdrantClient(
    path=str(VECTOR_DB_DIR)
)


def read_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    pages = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")

        if text.strip():
            pages.append({
                "page": page_num,
                "text": text
            })

    return pages


def chunk_text(text, chunk_size=700, overlap=120):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def create_collection():
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )


def ingest():
    VECTOR_DB_DIR.mkdir(exist_ok=True)

    create_collection()

    points = []
    bm25_chunks = []

    for pdf_path in PDF_DIR.glob("*.pdf"):
        print(f"Ingesting: {pdf_path.name}")

        category = pdf_path.stem.replace("_guideline", "")

        pages = read_pdf(pdf_path)

        for page in pages:
            chunks = chunk_text(page["text"])

            for chunk in chunks:
                embedding = model.encode(chunk).tolist()

                payload = {
                    "source": pdf_path.name,
                    "page": page["page"],
                    "text": chunk,
                    "category": category
                }

                points.append(
                    PointStruct(
                        id=str(uuid.uuid4()),
                        vector=embedding,
                        payload=payload
                    )
                )

                bm25_chunks.append(payload)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    with open(BM25_PATH, "w") as f:
        json.dump(bm25_chunks, f, indent=2)

    client.close()

    print(f"Inserted {len(points)} chunks into Qdrant")
    print(f"Saved {len(bm25_chunks)} chunks for BM25")


if __name__ == "__main__":
    ingest()