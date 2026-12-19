"""Batch embedding helpers built on top of app.gemini_client."""

from __future__ import annotations

from app.chunker import Chunk
from app.gemini_client import embed_texts
from app.config import get_logger

logger = get_logger(__name__)

# Gemini embedding API accepts a batch of texts per call; we keep batches
# modest to stay well within request size limits and to make retry/backoff
# failures cheaper to recover from.
_EMBED_BATCH_SIZE = 20


def embed_chunks(chunks: list[Chunk]) -> list[list[float]]:
    """Embed a list of knowledge-base chunks, batching requests.

    Args:
        chunks: Chunks produced by app.chunker.build_chunks.

    Returns:
        A list of embedding vectors, one per chunk, in the same order.
    """
    all_vectors: list[list[float]] = []
    for start in range(0, len(chunks), _EMBED_BATCH_SIZE):
        batch = chunks[start : start + _EMBED_BATCH_SIZE]
        texts = [c.text for c in batch]
        logger.info(
            "Embedding batch %d-%d of %d chunks...",
            start,
            start + len(batch) - 1,
            len(chunks),
        )
        vectors = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
        all_vectors.extend(vectors)
    return all_vectors
