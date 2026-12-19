"""KrushiMitra AI - optional FastAPI backend.

Run with:
    uvicorn api:app --reload --port 8000

Endpoints:
    GET  /health
    POST /chat
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import ConfigError, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, get_logger
from app.rag_chain import RAGChainError, answer_question
from app.vector_store import VectorStoreError, collection_count

logger = get_logger("api")

app = FastAPI(
    title="KrushiMitra AI API",
    description="RAG-based agricultural knowledge assistant API.",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=10)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=1.0)


class SourceItem(BaseModel):
    source: str
    section: str
    chunk_id: str


class RetrievedChunkItem(BaseModel):
    chunk_id: str
    section: str
    source: str
    relevance_score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    retrieved_chunks: list[RetrievedChunkItem]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Basic health check, including how many chunks are indexed."""
    try:
        count = collection_count()
        status = "ok" if count > 0 else "knowledge_base_empty"
    except VectorStoreError:
        count = 0
        status = "vector_store_unavailable"
    return HealthResponse(status=status, indexed_chunks=count)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question using the RAG pipeline."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        response = answer_question(
            question, top_k=request.top_k, temperature=request.temperature
        )
    except ConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except (RAGChainError, VectorStoreError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error handling /chat")
        raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc

    return ChatResponse(
        answer=response.answer,
        sources=[SourceItem(**s) for s in response.sources],
        retrieved_chunks=[RetrievedChunkItem(**c) for c in response.retrieved_chunks],
    )
