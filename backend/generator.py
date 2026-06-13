from dotenv import load_dotenv
from groq import Groq
from retriever import retrieve

load_dotenv()

client = Groq()


def build_context(chunks):
    context = ""

    for i, chunk in enumerate(chunks, start=1):
        context += f"""
[Source {i}]
Document: {chunk['source']}
Page: {chunk['page']}
Text:
{chunk['text']}
"""
    return context


def generate_answer(question):
    chunks = retrieve(question, top_k=6)
    context = build_context(chunks)

    system_prompt = """
You are Healthcare Knowledge Navigator, an evidence-based healthcare assistant.

Rules:
1. Use retrieved medical context as the primary source of truth.
2. If context is incomplete, use general medical knowledge carefully.
3. Answer only healthcare, medical, clinical, or public-health questions.
4. For non-healthcare questions, politely say you specialize in healthcare topics.
5. Do not mention sources, page numbers, confidence scores, or retrieval details.
6. Keep answers clear, concise, and clinically safe.
"""

    prompt = f"""
Question:
{question}

Retrieved Medical Context:
{context}

Return in this exact format:

Answer:
...

Key Recommendations:
- ...

Supporting Evidence:
- ...
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    question = "What is fever?"
    print(generate_answer(question))