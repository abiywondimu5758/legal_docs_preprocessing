from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .rag_service import get_rag_pipeline


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    citations: list
    ranking: list  # decoder retrieval order: [{ "rank", "case_number", "date", "case_type", "score" }, ...]


app = FastAPI(title="Cassation Bench RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _load_pipeline() -> None:
    # Initialize and warm up the RAG pipeline on startup
    get_rag_pipeline()


@app.post("/rag-answer", response_model=AnswerResponse)
def rag_answer_endpoint(req: QuestionRequest) -> AnswerResponse:
    pipeline = get_rag_pipeline()
    result = pipeline.answer(req.question)
    ranking = [
        {
            "rank": i + 1,
            "case_number": r.get("case_number", ""),
            "date": r.get("date", ""),
            "case_type": r.get("case_type", ""),
            "score": round(r.get("score", 0), 4),
        }
        for i, r in enumerate(result["retrieved"], start=1)
    ]
    return AnswerResponse(
        question=req.question,
        answer=result["answer"],
        citations=result["citations"],
        ranking=ranking,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

