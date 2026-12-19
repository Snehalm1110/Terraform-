"""ChromaDB-backed vector store for the KrushiMitra knowledge base.

ChromaDB persists to disk (vectorstore/), so once the knowledge base is
indexed via scripts/build_rag.py, the Streamlit/FastAPI apps can reopen
the same collection instantly without re-embedding.
"""

from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

from app.chunker import Chunk
from app.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, get_logger

logger = get_logger(__name__)


class VectorStoreError(Exception):
    """Raised when the vector store cannot be reached or is misused."""


@dataclass(frozen=True)
class SearchResult:
    """A single retrieved chunk with its similarity score and metadata."""

    chunk_id: str
    text: str
    section: str
    source: str
    relevance_score: float  # 0..1, higher = more relevant


def _get_client() -> chromadb.ClientAPI:
    try:
        return chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
    except Exception as exc:  # noqa: BLE001
        raise VectorStoreError(
            f"Could not initialize ChromaDB at '{CHROMA_PERSIST_DIR}': {exc}"
        ) from exc


def get_or_create_collection():
    """Return the KrushiMitra ChromaDB collection, creating it if needed."""
    client = _get_client()
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection():
    """Delete and recreate the collection (used when rebuilding the KB)."""
    client = _get_client()
    try:
        client.delete_collection(CHROMA_COLLECTION_NAME)
        logger.info("Deleted existing collection '%s'.", CHROMA_COLLECTION_NAME)
    except Exception:  # noqa: BLE001 - collection may not exist yet
        pass
    return client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> int:
    """Insert (or overwrite) chunks + embeddings into the vector store.

    Returns:
        The number of chunks indexed.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length.")
    if not chunks:
        return 0

    collection = reset_collection()
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[
            {"section": c.section, "source": c.source, "chunk_id": c.chunk_id}
            for c in chunks
        ],
    )
    logger.info("Indexed %d chunks into ChromaDB.", len(chunks))
    return len(chunks)


def collection_count() -> int:
    """Return how many chunks are currently indexed (0 if collection empty/missing)."""
    try:
        collection = get_or_create_collection()
        return collection.count()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read collection count: %s", exc)
        return 0


def _distance_to_relevance(distance: float) -> float:
    """Convert a Chroma cosine *distance* (0=identical) to a 0..1 relevance score."""
    # Cosine distance in Chroma is typically in [0, 2]; clamp defensively.
    score = 1.0 - (distance / 2.0)
    return max(0.0, min(1.0, score))


def similarity_search(query_embedding: list[float], top_k: int) -> list[SearchResult]:
    """Search the vector store for the top_k chunks most similar to a query.

    Args:
        query_embedding: The embedded user query.
        top_k: Number of results to return.

    Returns:
        A list of SearchResult, best match first. Empty list if the
        collection has no indexed chunks.
    """
    collection = get_or_create_collection()
    if collection.count() == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
    )

    out: list[SearchResult] = []
    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
        out.append(
            SearchResult(
                chunk_id=chunk_id,
                text=doc,
                section=meta.get("section", "Unknown"),
                source=meta.get("source", "Unknown"),
                relevance_score=_distance_to_relevance(dist),
            )
        )
    return out
