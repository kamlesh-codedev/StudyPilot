from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import math
import os
import time
from typing import Any

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Base exception for embedding generation failures."""


class EmbeddingDimensionMismatchError(EmbeddingError):
    """Raised when returned vector dimensions do not match expected dimensions."""


class NonRetryableEmbeddingError(EmbeddingError):
    """Raised for permanent errors (e.g., invalid API key, model, or request) that should not be retried."""


@dataclass
class EmbeddedChunk:
    """Chunk paired with its generated embedding vector and model metadata."""

    document_id: int
    page_number: int
    chunk_index: int
    content_type: str
    section_title: str
    content: str
    embedding: list[float]
    embedding_model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "content_type": self.content_type,
            "section_title": self.section_title,
            "content": self.content,
            "embedding": self.embedding,
            "embedding_model": self.embedding_model,
        }


def _is_transient_error(exc: Exception) -> bool:
    """
    Classify whether an exception is likely transient (rate limits, timeouts,
    temporary server/network issues) versus permanent (bad key, invalid argument, not found).
    """
    if isinstance(exc, (EmbeddingDimensionMismatchError, NonRetryableEmbeddingError, ValueError)):
        return False

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int):
        if status_code in {408, 429, 500, 502, 503, 504}:
            return True
        if 400 <= status_code < 500:
            return False

    msg = str(exc).lower()
    permanent_markers = (
        "api_key_invalid",
        "invalid argument",
        "permission_denied",
        "unauthenticated",
        "not_found",
        "model not found",
        "invalid_argument",
    )
    if any(marker in msg for marker in permanent_markers):
        return False

    transient_markers = (
        "429",
        "rate limit",
        "resource_exhausted",
        "quota",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline exceeded",
        "timed out",
        "timeout",
        "connection",
        "temporarily",
    )
    if any(marker in msg for marker in transient_markers):
        return True

    # Default to non-retryable for unknown client/SDK errors so bad configs fail fast
    return False


class EmbeddingProvider(ABC):
    """Abstract interface for embedding backends."""

    model_name: str
    dimensions: int | None

    @abstractmethod
    def embed_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        """Generate embedding vectors for a non-empty list of texts."""


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini API embeddings backend (supports free tier via AI Studio)."""

    def __init__(
        self,
        model_name: str = "gemini-embedding-001",
        dimensions: int | None = 768,
        api_key: str | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not resolved_key:
            raise NonRetryableEmbeddingError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set and no api_key was provided."
            )

        if dimensions is not None and dimensions <= 0:
            raise NonRetryableEmbeddingError("dimensions must be a positive integer.")

        self.client = genai.Client(api_key=resolved_key)
        self.model_name = model_name
        self.dimensions = dimensions

    def embed_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        if not texts:
            return []

        config = types.EmbedContentConfig(task_type=task_type)
        if self.dimensions is not None:
            config.output_dimensionality = self.dimensions

        response = self.client.models.embed_content(
            model=self.model_name,
            contents=texts,
            config=config,
        )

        embeddings = getattr(response, "embeddings", None) or []
        return [list(emb.values) for emb in embeddings]


def build_embedding_input(
    chunk: dict[str, Any],
    include_metadata_context: bool = True,
) -> str:
    """
    Build the text sent to the embedding model without mutating `chunk["content"]`.
    """
    content = str(chunk.get("content") or "").strip()
    if not content:
        raise ValueError(f"Chunk at index {chunk.get('chunk_index')} has empty content.")

    if not include_metadata_context:
        return content

    section = str(chunk.get("section_title") or "").strip()
    content_type = str(chunk.get("content_type") or "text").strip()

    prefix_parts: list[str] = []
    if section and section.lower() != "general":
        prefix_parts.append(f"Section: {section}")
    if content_type:
        prefix_parts.append(f"Type: {content_type}")

    if not prefix_parts:
        return content

    return f"[{' | '.join(prefix_parts)}]\n{content}"


class EmbeddingService:
    """Batched, retry-resilient embedding service for document chunks and queries."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        batch_size: int = 32,
        max_retries: int = 3,
        base_delay_seconds: float = 1.5,
        include_metadata_context: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        self.provider = provider
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.include_metadata_context = include_metadata_context
        self._expected_dim: int | None = provider.dimensions

    def _validate_vectors(self, vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count:
            raise EmbeddingError(
                f"Expected {expected_count} embeddings, received {len(vectors)}."
            )

        for vec in vectors:
            if not vec:
                raise EmbeddingError("Received an empty embedding vector.")

            if self._expected_dim is None:
                self._expected_dim = len(vec)
            elif len(vec) != self._expected_dim:
                raise EmbeddingDimensionMismatchError(
                    f"Expected embedding dimension {self._expected_dim}, got {len(vec)}."
                )

            if not all(math.isfinite(float(value)) for value in vec):
                raise EmbeddingError("Embedding contains invalid numeric values.")

    def _embed_with_retry(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[list[float]]:
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                vectors = self.provider.embed_batch(texts, task_type=task_type)
                self._validate_vectors(vectors, expected_count=len(texts))
                return vectors
            except (
                EmbeddingDimensionMismatchError,
                NonRetryableEmbeddingError,
                ValueError,
            ) as exc:
                raise
            except Exception as exc:
                last_exc = exc
                if not _is_transient_error(exc) or attempt == self.max_retries:
                    break
                sleep_for = self.base_delay_seconds * (2**attempt)
                logger.warning(
                    "Transient embedding error (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                    sleep_for,
                )
                time.sleep(sleep_for)

        raise EmbeddingError(
            f"Failed to generate embeddings after {self.max_retries + 1} attempts."
        ) from last_exc

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search or quiz-verification query string."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty.")
        vectors = self._embed_with_retry([cleaned], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    def embed_chunks(
        self,
        chunks: list[dict[str, Any]],
        as_dict: bool = True,
    ) -> list[dict[str, Any] | EmbeddedChunk]:
        """
        Embed a list of chunks in batches while preserving all chunk metadata.
        """
        if not chunks:
            return []

        prepared_inputs = [
            build_embedding_input(ch, include_metadata_context=self.include_metadata_context)
            for ch in chunks
        ]

        all_vectors: list[list[float]] = []
        for start in range(0, len(prepared_inputs), self.batch_size):
            batch_texts = prepared_inputs[start : start + self.batch_size]
            batch_vectors = self._embed_with_retry(batch_texts, task_type="RETRIEVAL_DOCUMENT")
            all_vectors.extend(batch_vectors)

        results: list[dict[str, Any] | EmbeddedChunk] = []
        for chunk, vector in zip(chunks, all_vectors, strict=True):
            item = EmbeddedChunk(
                document_id=int(chunk["document_id"]),
                page_number=int(chunk["page_number"]),
                chunk_index=int(chunk["chunk_index"]),
                content_type=str(chunk["content_type"]),
                section_title=str(chunk["section_title"]),
                content=str(chunk["content"]),
                embedding=vector,
                embedding_model=self.provider.model_name,
            )
            results.append(item.to_dict() if as_dict else item)

        return results


if __name__ == "__main__":
    sample_chunks = [
        {
            "document_id": 1,
            "page_number": 5,
            "chunk_index": 0,
            "content_type": "text",
            "section_title": "Normalization",
            "content": "Database normalization reduces data redundancy.",
        },
        {
            "document_id": 1,
            "page_number": 5,
            "chunk_index": 1,
            "content_type": "table",
            "section_title": "Normalization",
            "content": "| Normal Form | Goal |\n| --- | --- |\n| 1NF | Atomic values |",
        },
    ]

    provider = GeminiEmbeddingProvider(model_name="gemini-embedding-001", dimensions=768)
    service = EmbeddingService(provider=provider, batch_size=32)
    embedded = service.embed_chunks(sample_chunks)
    print(f"Embedded {len(embedded)} chunks; dim={len(embedded[0]['embedding'])}")
    print("Query vector len:", len(service.embed_query("What is 1NF?")))