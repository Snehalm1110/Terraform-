"""End-to-end RAG chain: question -> retrieval -> Gemini -> grounded answer."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.config import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, get_logger
from app.gemini_client import GeminiClientError, generate_answer
from app.prompts import SYSTEM_PROMPT, build_user_prompt
from app.retriever import retrieve_context
from app.vector_store import SearchResult, VectorStoreError

logger = get_logger(__name__)


class RAGChainError(Exception):
    """Raised when the RAG pipeline cannot produce an answer."""


@dataclass
class RAGResponse:
    """Structured response returned to both the Streamlit UI and the API."""

    answer: str
    sources: list[dict] = field(default_factory=list)
    retrieved_chunks: list[dict] = field(default_factory=list)
    used_fallback: bool = False


def _sources_from_results(results: list[SearchResult]) -> list[dict]:
    seen = set()
    sources = []
    for r in results:
        key = (r.source, r.section)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": r.source, "section": r.section, "chunk_id": r.chunk_id})
    return sources


def answer_question(
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    temperature: float = DEFAULT_TEMPERATURE,
) -> RAGResponse:
    """Run the full RAG pipeline for a single user question.

    Steps:
        1. Validate the question.
        2. Retrieve top_k relevant chunks from ChromaDB (embedding the
           query with Gemini first).
        3. Build a prompt containing ONLY the retrieved chunks.
        4. Call Gemini to generate a grounded answer.
        5. Return the answer together with source metadata for citation.

    Raises:
        RAGChainError: wraps any downstream failure (empty question,
            vector store unavailable, embedding failure, Gemini failure)
            into a single, UI-friendly exception type.
    """
    if not question or not question.strip():
        raise RAGChainError("Please enter a question before sending it.")

    try:
        context = retrieve_context(question, top_k=top_k)
    except VectorStoreError as exc:
        raise RAGChainError(
            f"The knowledge base is currently unavailable: {exc}"
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise RAGChainError(f"Failed to retrieve context for your question: {exc}") from exc

    if not context.results:
        # Knowledge base is empty / not built yet.
        return RAGResponse(
            answer=(
                "This information is not available in my current agricultural "
                "knowledge base. It looks like the knowledge base has not been "
                "indexed yet -- please run the 'Rebuild Knowledge Base' step first."
            ),
            sources=[],
            retrieved_chunks=[],
            used_fallback=True,
        )

    user_prompt = build_user_prompt(
        question=question, context_text=context.as_context_text()
    )

    try:
        answer_text = generate_answer(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=temperature,
        )
    except GeminiClientError as exc:
        raise RAGChainError(f"Gemini API request failed: {exc}") from exc

    retrieved_chunks = [
        {
            "chunk_id": r.chunk_id,
            "section": r.section,
            "source": r.source,
            "relevance_score": round(r.relevance_score, 3),
            "text": r.text,
        }
        for r in context.results
    ]

    return RAGResponse(
        answer=answer_text,
        sources=_sources_from_results(context.results),
        retrieved_chunks=retrieved_chunks,
        used_fallback=not context.has_relevant_context,
    )
