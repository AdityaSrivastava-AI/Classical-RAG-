from fastapi import FastAPI
from pydantic import BaseModel
from app.rag import RAGPipeline

app = FastAPI()
rag = RAGPipeline(vectorstore_path="vectorstore")


class QueryRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(request: QueryRequest):
    context = rag.retrieve(request.question)
    answer = rag.generate(request.question, context)

    return {
        "question": request.question,
        "answer": answer
    }
