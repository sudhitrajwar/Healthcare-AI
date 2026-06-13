from fastapi import FastAPI
from pydantic import BaseModel
from generator import generate_answer

app = FastAPI(
    title="Healthcare Knowledge Navigator",
    description="Medical RAG assistant with evidence-based citations",
    version="1.0.0"
)


class QueryRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "Healthcare Knowledge Navigator API is running"
    }


@app.post("/ask")
def ask_question(request: QueryRequest):
    answer = generate_answer(request.question)

    return {
        "question": request.question,
        "answer": answer
    }