"""Unit tests for app.chunker. These tests do not call any external API."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app.chunker import build_chunks, clean_text, load_document, _split_into_sections
from app.config import KNOWLEDGE_BASE_PATH


def test_load_document_reads_knowledge_base():
    text = load_document(KNOWLEDGE_BASE_PATH)
    assert len(text) > 1000
    assert "Soil Testing" in text


def test_load_document_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_document(Path("data/does_not_exist.md"))


def test_clean_text_collapses_blank_lines():
    raw = "Line1\n\n\n\n\nLine2\r\nLine3   \n"
    cleaned = clean_text(raw)
    assert "\n\n\n" not in cleaned
    assert "Line2" in cleaned
    assert not cleaned.endswith(" ")


def test_split_into_sections_finds_headings():
    text = "# Title\n\n## Section A\nBody A\n\n## Section B\nBody B\n"
    sections = _split_into_sections(text)
    titles = [t for t, _ in sections]
    assert "Section A" in titles
    assert "Section B" in titles


def test_build_chunks_respects_chunk_size():
    long_body = ("This is a sentence about soil health. " * 100).strip()
    text = f"## Test Section\n{long_body}"
    chunks = build_chunks(text, source="unit_test.md", chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        # Allow some slack for the recursive splitter's fallback behaviour.
        assert len(c.text) <= 350
        assert c.section == "Test Section"
        assert c.source == "unit_test.md"


def test_build_chunks_ids_are_unique():
    text = load_document(KNOWLEDGE_BASE_PATH)
    chunks = build_chunks(clean_text(text), source=KNOWLEDGE_BASE_PATH.name)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert len(chunks) > 10


def test_build_chunks_empty_text_returns_empty_list():
    chunks = build_chunks("", source="empty.md")
    assert chunks == []
