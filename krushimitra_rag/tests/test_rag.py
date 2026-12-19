"""Tests for app.rag_chain using mocked retrieval + generation.

These tests verify the RAG orchestration logic (error handling, source
formatting, empty-KB fallback) without making real network calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app import rag_chain
from app.retriever import RetrievedContext
from app.vector_store import SearchResult


def _fake_results() -> list[SearchResult]:
    return [
        SearchResult(
            chunk_id="soil_testing_00",
            text="Soil testing helps determine pH and nutrient levels.",
            section="Soil Testing",
            source="agriculture_knowledge.md",
            relevance_score=0.87,
        ),
        SearchResult(
            chunk_id="npk_00",
            text="NPK stands for Nitrogen, Phosphorus, and Potassium.",
            section="NPK",
            source="agriculture_knowledge.md",
            relevance_score=0.52,
        ),
    ]


def test_answer_question_empty_question_raises():
    with pytest.raises(rag_chain.RAGChainError):
        rag_chain.answer_question("   ")


def test_answer_question_empty_kb_returns_fallback(monkeypatch):
    monkeypatch.setattr(
        rag_chain, "retrieve_context", lambda q, top_k: RetrievedContext(results=[])
    )
    response = rag_chain.answer_question("माती परीक्षण का करावे?")
    assert response.used_fallback is True
    assert "not available" in response.answer.lower()
    assert response.sources == []


def test_answer_question_happy_path(monkeypatch):
    monkeypatch.setattr(
        rag_chain,
        "retrieve_context",
        lambda q, top_k: RetrievedContext(results=_fake_results()),
    )
    monkeypatch.setattr(
        rag_chain, "generate_answer", lambda **kwargs: "Soil testing is important because..."
    )

    response = rag_chain.answer_question("Why is soil testing important?")

    assert "Soil testing" in response.answer
    assert len(response.sources) == 2
    assert {"source", "section", "chunk_id"} <= set(response.sources[0].keys())
    assert len(response.retrieved_chunks) == 2
    assert response.retrieved_chunks[0]["relevance_score"] == 0.87


def test_answer_question_gemini_failure_raises_rag_chain_error(monkeypatch):
    from app.gemini_client import GeminiClientError

    monkeypatch.setattr(
        rag_chain,
        "retrieve_context",
        lambda q, top_k: RetrievedContext(results=_fake_results()),
    )

    def _raise(**kwargs):
        raise GeminiClientError("simulated failure")

    monkeypatch.setattr(rag_chain, "generate_answer", _raise)

    with pytest.raises(rag_chain.RAGChainError):
        rag_chain.answer_question("Why is soil testing important?")


def test_sources_from_results_deduplicates():
    dup_results = _fake_results() + [_fake_results()[0]]
    sources = rag_chain._sources_from_results(dup_results)
    assert len(sources) == 2
