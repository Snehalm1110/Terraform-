"""Markdown-aware text loading, cleaning, and chunking.

The chunker is intentionally dependency-free (no LangChain) so the
project's core RAG mechanics stay transparent and easy to audit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, get_logger

logger = get_logger(__name__)

_HEADING_RE = re.compile(r"^#{1,3}\s+(.*)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    """A single chunk of the knowledge base, ready to be embedded."""

    chunk_id: str
    text: str
    section: str
    source: str


def load_document(path: Path) -> str:
    """Load a UTF-8 text/markdown document from disk.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is empty.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Knowledge base file not found at {path}. "
            "Make sure data/agriculture_knowledge.md exists."
        )
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Knowledge base file at {path} is empty.")
    return text


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving markdown structure."""
    # Normalize Windows/Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 3+ blank lines into a single blank line.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing whitespace on each line.
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split the document into (section_title, section_body) pairs.

    A "section" is the text following a level 1-3 markdown heading, up to
    (but not including) the next heading of level <= that heading's level.
    Splitting by section first (before character-chunking) means each
    chunk's metadata can carry a meaningful, human-readable section name
    for citation purposes.
    """
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("Document", text)]

    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def _split_text_recursive(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split ``text`` into overlapping chunks of roughly ``chunk_size`` chars.

    Splits preferentially on paragraph boundaries, then sentence
    boundaries, then falls back to a hard character split, so chunk
    boundaries land on natural language breaks whenever possible.
    """
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[str] = []
    _recursive_split(text, chunk_size, chunk_overlap, separators, chunks)
    return chunks


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str],
    out: list[str],
) -> None:
    text = text.strip()
    if not text:
        return
    if len(text) <= chunk_size:
        out.append(text)
        return

    sep = separators[0] if separators else ""
    remaining_separators = separators[1:] if len(separators) > 1 else []

    if sep:
        pieces = text.split(sep)
    else:
        pieces = list(text)

    current = ""
    for piece in pieces:
        candidate = (current + sep + piece) if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                if len(current) > chunk_size and remaining_separators:
                    _recursive_split(
                        current, chunk_size, chunk_overlap, remaining_separators, out
                    )
                else:
                    out.append(current.strip())
            # Start new current, carrying overlap from the tail of the
            # previous chunk to preserve context across the boundary.
            overlap_text = out[-1][-chunk_overlap:] if out and chunk_overlap else ""
            current = (overlap_text + sep + piece).strip() if overlap_text else piece
            if len(current) > chunk_size:
                if remaining_separators:
                    _recursive_split(
                        current, chunk_size, chunk_overlap, remaining_separators, out
                    )
                    current = ""
                else:
                    # Hard fallback: character-level slicing.
                    for i in range(0, len(current), chunk_size - chunk_overlap):
                        out.append(current[i : i + chunk_size].strip())
                    current = ""
    if current.strip():
        out.append(current.strip())


def build_chunks(
    raw_text: str,
    *,
    source: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Clean, section-split, and character-chunk a document into Chunks.

    Args:
        raw_text: The raw markdown text loaded from disk.
        source: A human-readable source label (e.g. filename) stored in
            chunk metadata for citation purposes.
        chunk_size: Target max chunk length in characters.
        chunk_overlap: Overlap (in characters) between consecutive chunks.

    Returns:
        A list of Chunk objects with stable, sequential IDs.
    """
    cleaned = clean_text(raw_text)
    sections = _split_into_sections(cleaned)

    chunks: list[Chunk] = []
    global_index = 0
    for title, body in sections:
        pieces = _split_text_recursive(body, chunk_size, chunk_overlap)
        section_slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:40] or "section"
        for local_index, piece in enumerate(pieces):
            chunk_id = f"{section_slug}_{local_index:02d}"
            chunks.append(
                Chunk(chunk_id=chunk_id, text=piece, section=title, source=source)
            )
            global_index += 1

    logger.info("Built %d chunks from %d sections.", len(chunks), len(sections))
    return chunks
