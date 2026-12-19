"""Thin, defensive wrapper around the official google-genai SDK.

Every Gemini API call in the project goes through this module so that
error handling (missing key, rate limits, transient failures) is
implemented once and reused everywhere.
"""

from __future__ import annotations

import time
from typing import Any

from google import genai
from google.genai import types

from app.config import (
    EMBEDDING_OUTPUT_DIMENSIONALITY,
    GEMINI_CHAT_MODEL,
    GEMINI_EMBEDDING_MODEL,
    get_logger,
    require_api_key,
)

logger = get_logger(__name__)

_MAX_RETRIES = 3
_RETRY_BACKOFF_SECONDS = 2.0


class GeminiClientError(Exception):
    """Raised when a Gemini API call fails after retries, or is misused."""


_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Return a cached, lazily-initialized genai.Client instance.

    Raises:
        ConfigError: if GEMINI_API_KEY is not configured.
    """
    global _client
    if _client is None:
        api_key = require_api_key()
        _client = genai.Client(api_key=api_key)
        logger.info("Initialized Gemini client.")
    return _client


def _with_retries(fn, *, what: str):
    """Run ``fn`` with simple exponential-backoff retries.

    Retries are intended to absorb transient network issues / rate limits.
    After exhausting retries, a GeminiClientError is raised with a
    user-friendly message.
    """
    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - we deliberately catch broadly here
            last_exc = exc
            logger.warning(
                "Gemini call failed (%s) on attempt %d/%d: %s",
                what,
                attempt,
                _MAX_RETRIES,
                exc,
            )
            if attempt < _MAX_RETRIES:
                time.sleep(_RETRY_BACKOFF_SECONDS * attempt)
    raise GeminiClientError(
        f"Gemini API call for '{what}' failed after {_MAX_RETRIES} attempts: {last_exc}"
    ) from last_exc


def embed_texts(
    texts: list[str],
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list[list[float]]:
    """Embed a batch of texts using the Gemini embedding model.

    Args:
        texts: List of text strings to embed.
        task_type: One of "RETRIEVAL_DOCUMENT" (for indexing knowledge-base
            chunks) or "RETRIEVAL_QUERY" (for embedding a user question).
            Using the correct task_type improves retrieval quality because
            the embedding model optimizes the vector differently for each.

    Returns:
        A list of embedding vectors (one per input text, same order).
    """
    if not texts:
        return []

    client = get_client()

    def _call() -> list[list[float]]:
        response = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_OUTPUT_DIMENSIONALITY,
            ),
        )
        return [list(e.values) for e in response.embeddings]

    return _with_retries(_call, what=f"embed_texts(n={len(texts)}, task={task_type})")


def embed_query(query: str) -> list[float]:
    """Embed a single user query for similarity search."""
    if not query or not query.strip():
        raise ValueError("Cannot embed an empty query.")
    vectors = embed_texts([query], task_type="RETRIEVAL_QUERY")
    return vectors[0]


def generate_answer(
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_output_tokens: int = 1024,
) -> str:
    """Generate a grounded answer from Gemini given a system + user prompt.

    Args:
        system_prompt: Instructions describing how the model should behave
            (the KrushiMitra RAG system prompt).
        user_prompt: The user's question plus retrieved context.
        temperature: Sampling temperature (lower = more deterministic,
            appropriate for a grounded Q&A assistant).
        max_output_tokens: Upper bound on generated tokens.

    Returns:
        The generated answer text.
    """
    client = get_client()

    def _call() -> str:
        response = client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise GeminiClientError("Gemini returned an empty response.")
        return text

    return _with_retries(_call, what="generate_answer")
