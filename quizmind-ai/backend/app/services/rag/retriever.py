from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from distro import name

from embedding_service import EmbeddingService
from vector_store import SearchHit, VectorStore


class RetrieverError(Exception):
    """Base exception for retrieval failures."""


@dataclass
class RetrievalResult:
    """Structured retrieval output for a query or quiz-verification prompt."""

    query: str
    hits: list[SearchHit]
    document_id: int | None = None
    content_type: str | None = None
    section_title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "document_id": self.document_id,
            "content_type": self.content_type,
            "section_title": self.section_title,
            "hits": [hit.to_dict() for hit in self.hits],
        }


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _validate_score_threshold(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not -1.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be between -1.0 and 1.0.")
    return float(value)


class Retriever:
    """
    High-level retrieval layer combining `EmbeddingService` and `VectorStore`.
    Supports standard RAG lookup, filtered retrieval, and quiz-claim verification.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        default_top_k: int = 5,
        default_min_score: float | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = _validate_positive_int(default_top_k, "default_top_k")
        self.default_min_score = _validate_score_threshold(default_min_score, "default_min_score")

        self._validate_compatibility()

    def _validate_compatibility(self) -> None:
        """Ensure embedding service and vector store agree on model and dimensions when both set."""
        raw_provider_model = getattr(self.embedding_service.provider, "model_name", None)
        raw_store_model = getattr(self.vector_store, "embedding_model", None)

        provider_model = str(raw_provider_model).strip() if raw_provider_model else None
        store_model = str(raw_store_model).strip() if raw_store_model else None

        if provider_model and store_model and provider_model != store_model:
            raise RetrieverError(
                f"Embedding model mismatch between EmbeddingService ('{provider_model}') "
                f"and VectorStore ('{store_model}')."
            )

        provider_dim = getattr(self.embedding_service.provider, "dimensions", None)
        store_dim = getattr(self.vector_store, "dimensions", None)
        for name, dim in (
            ("EmbeddingService", provider_dim),
            ("VectorStore", store_dim),
        ):
            if dim is not None and (
                isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            ):
                raise RetrieverError(
                f"Invalid vector dimension for {name}: expected a positive integer, "
                f"got {dim!r} ({type(dim).__name__})."
                )

        if (
            provider_dim is not None
            and store_dim is not None
            and provider_dim != store_dim
        ):
            raise RetrieverError(
                f"Vector dimension mismatch between EmbeddingService ({provider_dim}) "
                f"and VectorStore ({store_dim})."
            )


    @staticmethod
    def _clean_query(query: str) -> str:
        if not isinstance(query, str):
            raise ValueError("Query must be a string.")

        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query string cannot be empty.")
        return cleaned

    @staticmethod
    def _deduplicate_hits(hits: list[SearchHit]) -> list[SearchHit]:
        """Keep the highest-scoring hit per `(document_id, chunk_index)`."""
        best_by_key: dict[tuple[int, int], SearchHit] = {}
        for hit in hits:
            key = (hit.document_id, hit.chunk_index)
            existing = best_by_key.get(key)
            if existing is None or hit.score > existing.score:
                best_by_key[key] = hit

        deduped = list(best_by_key.values())
        deduped.sort(key=lambda item: item.score, reverse=True)
        return deduped

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        document_id: int | None = None,
        content_type: str | None = None,
        section_title: str | None = None,
        min_score: float | None = None,
        as_dict: bool = False,
    ) -> list[SearchHit] | dict[str, Any]:
        """
        Embed `query` and retrieve top-k matching chunks from `vector_store`.
        """
        cleaned_query = self._clean_query(query)
        resolved_top_k = (
            self.default_top_k
            if top_k is None
            else _validate_positive_int(top_k, "top_k")
        )
        resolved_min_score = (
            self.default_min_score
            if min_score is None
            else _validate_score_threshold(min_score, "min_score")
        )

        if content_type is not None and content_type not in {"text", "table"}:
            raise ValueError("content_type must be 'text', 'table', or None.")

        query_vec = self.embedding_service.embed_query(cleaned_query)

        raw_hits = self.vector_store.query(
            query_embedding=query_vec,
            top_k=resolved_top_k,
            document_id=document_id,
            content_type=content_type,
            section_title=section_title,
            min_score=resolved_min_score,
        )

        hits = self._deduplicate_hits(raw_hits)[:resolved_top_k]
        if not as_dict:
            return hits

        return RetrievalResult(
            query=cleaned_query,
            hits=hits,
            document_id=document_id,
            content_type=content_type,
            section_title=section_title,
        ).to_dict()

    def retrieve_for_quiz_verification(
        self,
        question_or_claim: str,
        document_id: int | None = None,
        section_title: str | None = None,
        prefer_tables_first: bool = False,
        top_k: int = 4,
        min_score: float | None = None,
    ) -> list[SearchHit]:
        """
        Retrieve evidence chunks to verify a quiz question or answer claim.
        Optionally prioritizes `content_type == 'table'` matches while ordering
        highest-scoring results first within each group.
        """
        cleaned = self._clean_query(question_or_claim)
        resolved_top_k = _validate_positive_int(top_k, "top_k")
        resolved_min_score = (
            self.default_min_score
            if min_score is None
            else _validate_score_threshold(min_score, "min_score")
        )
        query_vec = self.embedding_service.embed_query(cleaned)

        if not prefer_tables_first:
            raw_hits = self.vector_store.query(
                query_embedding=query_vec,
                top_k=resolved_top_k,
                document_id=document_id,
                content_type=None,
                section_title=section_title,
                min_score=resolved_min_score,
            )
            return self._deduplicate_hits(raw_hits)[:resolved_top_k]

        table_hits = self.vector_store.query(
            query_embedding=query_vec,
            top_k=resolved_top_k,
            document_id=document_id,
            content_type="table",
            section_title=section_title,
            min_score=resolved_min_score,
        )
        general_hits = self.vector_store.query(
            query_embedding=query_vec,
            top_k=resolved_top_k,
            document_id=document_id,
            content_type=None,
            section_title=section_title,
            min_score=resolved_min_score,
        )

        combined = self._deduplicate_hits([*table_hits, *general_hits])
        table_ids = {(hit.document_id, hit.chunk_index) for hit in table_hits}
        combined.sort(
            key=lambda hit: (
                (hit.document_id, hit.chunk_index) not in table_ids,
                -hit.score,
            )
        )
        return combined[:resolved_top_k]