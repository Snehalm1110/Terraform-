"""Query-time retrieval: embed a question and fetch relevant KB chunks."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import DEFAULT_TOP_K, MIN_RELEVANCE_SCORE, get_logger
from app.gemini_client import embed_query
from app.vector_store import SearchResult, similarity_search

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedContext:
    """The result of a retrieval call: chunks plus a convenience flag."""

    results: list[SearchResult]

    @property
    def has_relevant_context(self) -> bool:
        """True if at least one retrieved chunk clears the relevance bar."""
        return any(r.relevance_score >= MIN_RELEVANCE_SCORE for r in self.results)

    def as_context_text(self) -> str:
        """Render retrieved chunks as a single context string for the LLM prompt."""
        blocks = []
        for i, r in enumerate(self.results, start=1):
            blocks.append(
                f"[Context {i} | Section: {r.section} | Chunk ID: {r.chunk_id} | "
                f"Relevance: {r.relevance_score:.2f}]\n{r.text}"
            )
        return "\n\n".join(blocks)


def retrieve_context(query: str, top_k: int = DEFAULT_TOP_K) -> RetrievedContext:
    """Embed ``query`` and retrieve the top_k most relevant KB chunks.

    Args:
        query: The user's natural-language question.
        top_k: How many chunks to retrieve.

    Returns:
        A RetrievedContext wrapping the ranked SearchResults. Never sends
        the entire document to Gemini -- only these retrieved chunks are
        used downstream in app.rag_chain.
    """
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")

    query_vector = embed_query(query)
    results = similarity_search(query_vector, top_k=top_k)

    logger.info(
        "Retrieved %d chunks for query %r (top score: %.3f)",
        len(results),
        query,
        results[0].relevance_score if results else 0.0,
    )
    return RetrievedContext(results=results)
