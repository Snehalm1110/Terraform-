#!/usr/bin/env python3
"""Build (or rebuild) the KrushiMitra vector store from the knowledge base.

Usage:
    python scripts/build_rag.py

Steps performed:
    1. Load data/agriculture_knowledge.md
    2. Clean + split it into chunks (see app.chunker for the chunking
       strategy and CHUNK_SIZE/CHUNK_OVERLAP rationale)
    3. Generate embeddings for each chunk using the Gemini embedding API
    4. Store the embeddings + text + metadata (source, section, chunk_id)
       in a local, persistent ChromaDB collection
    5. Print a summary of how many chunks were indexed
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as `python scripts/build_rag.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chunker import build_chunks, clean_text, load_document  # noqa: E402
from app.config import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    ConfigError,
    KNOWLEDGE_BASE_PATH,
    get_logger,
    require_api_key,
)
from app.embeddings import embed_chunks  # noqa: E402
from app.vector_store import VectorStoreError, upsert_chunks  # noqa: E402

logger = get_logger("build_rag")


def main() -> int:
    print("=" * 70)
    print("KrushiMitra AI - Knowledge Base Indexing")
    print("=" * 70)

    try:
        require_api_key()
    except ConfigError as exc:
        print(f"\n[ERROR] {exc}\n")
        return 1

    try:
        raw_text = load_document(KNOWLEDGE_BASE_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}\n")
        return 1

    cleaned = clean_text(raw_text)
    print(f"Loaded knowledge base: {KNOWLEDGE_BASE_PATH}")
    print(f"Document length: {len(cleaned)} characters (~{len(cleaned.split())} words)")
    print(f"Chunking config: CHUNK_SIZE={CHUNK_SIZE}, CHUNK_OVERLAP={CHUNK_OVERLAP}")

    chunks = build_chunks(
        cleaned,
        source=KNOWLEDGE_BASE_PATH.name,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    if not chunks:
        print("\n[ERROR] No chunks were produced from the document.\n")
        return 1

    print(f"\nGenerated {len(chunks)} chunks. Requesting embeddings from Gemini...")

    try:
        vectors = embed_chunks(chunks)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[ERROR] Embedding generation failed: {exc}\n")
        return 1

    try:
        indexed_count = upsert_chunks(chunks, vectors)
    except VectorStoreError as exc:
        print(f"\n[ERROR] Failed to write to ChromaDB: {exc}\n")
        return 1

    print("\n" + "=" * 70)
    print(f"SUCCESS: Indexed {indexed_count} chunks into ChromaDB.")
    print(f"Vector store location: vectorstore/")
    print("=" * 70)

    # Print a small sample for sanity-checking.
    print("\nSample of indexed chunks:")
    for c in chunks[:3]:
        preview = c.text[:100].replace("\n", " ")
        print(f"  - [{c.chunk_id}] ({c.section}): {preview}...")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
