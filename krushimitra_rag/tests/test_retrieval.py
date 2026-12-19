"""Tests for the vector store and retriever, using mocked Gemini embeddings.

These tests do NOT require a real GEMINI_API_KEY -- they monkeypatch the
embedding calls so the ChromaDB indexing/search logic can be verified in
isolation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app import vector_store
from app.chunker import Chunk


@pytest.fixture(autouse=True)
def _isolated_collection(monkeypatch):
    """Point the vector store at a throwaway collection for each test."""
    monkeypatch.setattr(vector_store, "CHROMA_COLLECTION_NAME", "test_krushimitra_collection")
    yield
    # Best-effort cleanup so tests don't leak state into each other.
    try:
        client = vector_store._get_client()
        client.delete_collection("test_krushimitra_collection")
    except Exception:
        pass


def _fake_vector(seed: float, dim: int = 8) -> list[float]:
    """Return a small deterministic 'embedding' for testing similarity search."""
    return [seed + i * 0.01 for i in range(dim)]


def test_upsert_and_count():
    chunks = [
        Chunk(chunk_id="a_00", text="Soil testing helps determine pH.", section="Soil Testing", source="kb.md"),
        Chunk(chunk_id="b_00", text="Drip irrigation saves water.", section="Drip Irrigation", source="kb.md"),
    ]
    vectors = [_fake_vector(0.1), _fake_vector(0.9)]
    count = vector_store.upsert_chunks(chunks, vectors)
    assert count == 2
    assert vector_store.collection_count() == 2


def test_similarity_search_returns_closest_match():
    chunks = [
        Chunk(chunk_id="a_00", text="Soil testing helps determine pH.", section="Soil Testing", source="kb.md"),
        Chunk(chunk_id="b_00", text="Drip irrigation saves water.", section="Drip Irrigation", source="kb.md"),
    ]
    vectors = [_fake_vector(0.1), _fake_vector(0.9)]
    vector_store.upsert_chunks(chunks, vectors)

    # Query vector close to the first chunk's vector.
    query_vector = _fake_vector(0.11)
    results = vector_store.similarity_search(query_vector, top_k=1)

    assert len(results) == 1
    assert results[0].chunk_id == "a_00"
    assert 0.0 <= results[0].relevance_score <= 1.0


def test_similarity_search_empty_collection_returns_empty_list():
    results = vector_store.similarity_search(_fake_vector(0.5), top_k=3)
    assert results == []


def test_mismatched_lengths_raises_value_error():
    chunks = [Chunk(chunk_id="a_00", text="text", section="S", source="kb.md")]
    with pytest.raises(ValueError):
        vector_store.upsert_chunks(chunks, [])


def test_retrieve_context_uses_embed_query(monkeypatch):
    from app import retriever

    chunks = [
        Chunk(chunk_id="a_00", text="Soil testing helps determine pH.", section="Soil Testing", source="kb.md"),
    ]
    vector_store.upsert_chunks(chunks, [_fake_vector(0.1)])

    monkeypatch.setattr(retriever, "embed_query", lambda q: _fake_vector(0.1))

    context = retriever.retrieve_context("माती परीक्षण का करावे?", top_k=1)
    assert len(context.results) == 1
    assert context.results[0].section == "Soil Testing"
    assert "Soil Testing" in context.as_context_text()
