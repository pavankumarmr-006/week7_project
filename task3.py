import os
import re

from dotenv import load_dotenv
from google import genai

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from task2 import search

# Load API keys
load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = "gemini-2.5-flash"

app = FastAPI(
    title="Enterprise Knowledge Assistant"
)


# Request format
class Question(BaseModel):
    question: str


# Gemini answer generation
def generate_answer(question, context):

    prompt = f"""
    You are a company knowledge assistant.

    Answer using ONLY the provided context.

    Add citations exactly in this format:
    [filename, p.1]

    If the answer is not available, say:
    Information not found in company documents.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text


# Check citations
def validate_citation(answer, sources):

    for source in sources:

        citation = (
            f'[{source["file"]}, p.{source["page"]}]'
        )

        if citation in answer:
            return True

    return False


# Main RAG function
def get_answer(question):

    results = search(question)

    if not results:

        return {
            "answer": "Information not found in company documents.",
            "sources": [],
            "confidence": 0.0
        }

    context = ""
    sources = []

    for result in results:

        filename = result["metadata"]["file_name"]
        page = result["metadata"]["page"]

        context += (
            f'\n{result["text"]} '
            f'[{filename}, p.{page}]\n'
        )

        sources.append({
            "file": filename,
            "page": page,
            "snippet": result["text"][:200]
        })

    # Generate Gemini answer
    answer = generate_answer(question, context)

    # Validate citation
    if not validate_citation(answer, sources):

        answer = (
            "I could not generate an answer "
            "with a valid source citation."
        )

        confidence = 0.0

    else:
        confidence = 0.86

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence
    }


# Health API
@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# Ask API
@app.post("/ask")
def ask(
    request: Question,
    x_api_key: str = Header(default="")
):

    expected_key = os.getenv(
        "API_KEY",
        "mysecret123"
    )

    if x_api_key != expected_key:

        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    try:

        return get_answer(request.question)

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Gemini or retrieval service failed. Please try again."
        )