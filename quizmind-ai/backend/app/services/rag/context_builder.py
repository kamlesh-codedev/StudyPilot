from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from vector_store import SearchHit


class ContextBuilderError(Exception):
    """Base exception for context assembly errors."""


@dataclass
class Citation:
    """Structured source citation derived from a retrieved chunk."""

    citation_index: int
    document_id: int
    page_number: int
    chunk_index: int
    section_title: str
    content_type: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_index": self.citation_index,
            "document_id": self.document_id,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "section_title": self.section_title,
            "content_type": self.content_type,
            "score": self.score,
        }


@dataclass
class BuiltContext:
    """Assembled prompt context string plus structured citations."""

    context_text: str
    citations: list[Citation]
    included_hits_count: int
    dropped_hits_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_text": self.context_text,
            "citations": [c.to_dict() for c in self.citations],
            "included_hits_count": self.included_hits_count,
            "dropped_hits_count": self.dropped_hits_count,
        }


_REQUIRED_HIT_KEYS = {
    "document_id",
    "page_number",
    "chunk_index",
    "content",
}


def _fit_text_to_budget(text: str, max_chars: int) -> str:
    """Fit header/fallback text within `max_chars` without touching source blocks."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return "." * max_chars
    return text[: max_chars - 3].rstrip() + "..."


def _validate_hits_list(hits: Any) -> list[SearchHit | dict[str, Any]]:
    if not isinstance(hits, list):
        raise ValueError("hits must be a list.")
    return hits


def _parse_int_field(raw_val: Any, field_name: str, record_label: str) -> int:
    if isinstance(raw_val, bool):
        raise ContextBuilderError(
            f"Retrieved hit '{record_label}' has boolean value for integer field '{field_name}'."
        )
    try:
        return int(raw_val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContextBuilderError(
            f"Retrieved hit '{record_label}' has invalid integer field '{field_name}': {raw_val!r}."
        ) from exc


def _normalize_hit(hit: SearchHit | dict[str, Any]) -> SearchHit:
    if isinstance(hit, SearchHit):
        if isinstance(hit.score, bool) or not math.isfinite(float(hit.score)):
            raise ContextBuilderError("Hit score must be finite.")
        return hit

    if not isinstance(hit, dict):
        raise ContextBuilderError(
            f"Retrieved hit must be a SearchHit or dict, got {type(hit).__name__}."
        )

    missing = _REQUIRED_HIT_KEYS - hit.keys()
    if missing:
        raise ContextBuilderError(
            f"Retrieved hit is missing required fields: {sorted(missing)}."
        )

    raw_doc_id = hit["document_id"]
    raw_chunk_idx = hit["chunk_index"]
    label = f"doc={raw_doc_id},chunk={raw_chunk_idx}"

    doc_id = _parse_int_field(raw_doc_id, "document_id", label)
    page_number = _parse_int_field(hit["page_number"], "page_number", label)
    chunk_index = _parse_int_field(raw_chunk_idx, "chunk_index", label)

    raw_score = hit.get("score", 0.0)
    if isinstance(raw_score, bool):
        raise ContextBuilderError(f"Retrieved hit '{label}' has boolean score.")
    try:
        score = float(raw_score)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContextBuilderError(
            f"Retrieved hit '{label}' has non-numeric score: {raw_score!r}."
        ) from exc

    if not math.isfinite(score):
        raise ContextBuilderError("Hit score must be finite.")

    raw_content = hit["content"]
    if raw_content is None:
        raise ContextBuilderError(f"Retrieved hit '{label}' has null content.")

    raw_content_type = hit.get("content_type", "text")
    raw_section_title = hit.get("section_title", "General")
    raw_model = hit.get("embedding_model")

    return SearchHit(
        id=str(hit.get("id") or f"doc_{doc_id}_chunk_{chunk_index}"),
        score=score,
        document_id=doc_id,
        page_number=page_number,
        chunk_index=chunk_index,
        content_type=str(raw_content_type) if raw_content_type is not None else "text",
        section_title=str(raw_section_title) if raw_section_title is not None else "General",
        content=str(raw_content),
        embedding_model=str(raw_model) if raw_model is not None else None,
    )


class ContextBuilder:
    """
    Formats retrieved chunks into structured, citation-backed context for
    RAG answer generation and quiz question verification.
    """

    def __init__(
        self,
        max_context_chars: int = 6000,
        include_scores: bool = False,
    ) -> None:
        if (
            isinstance(max_context_chars, bool)
            or not isinstance(max_context_chars, int)
            or max_context_chars <= 0
        ):
            raise ValueError("max_context_chars must be a positive integer.")

        self.max_context_chars = max_context_chars
        self.include_scores = bool(include_scores)

    def _format_source_block(
        self,
        citation_num: int,
        hit: SearchHit,
    ) -> str:
        header_parts = [
            f"[Source {citation_num}]",
            f"Doc ID: {hit.document_id}",
            f"Page: {hit.page_number}",
            f"Chunk: {hit.chunk_index}",
            f"Section: {hit.section_title}",
            f"Type: {hit.content_type}",
        ]
        if self.include_scores:
            header_parts.append(f"Score: {hit.score:.4f}")

        header = " | ".join(header_parts)
        body = hit.content.strip()
        return f"{header}\n{body}"

    def build_context(
        self,
        hits: list[SearchHit | dict[str, Any]],
        query: str | None = None,
        as_dict: bool = False,
    ) -> BuiltContext | dict[str, Any]:
        """
        Assemble retrieved hits into a bounded context string with numbered citations.
        Preserves complete source blocks and stops adding blocks when `max_context_chars`
        would be exceeded.
        """
        if query is not None and not isinstance(query, str):
            raise ValueError("query must be a string or None.")

        validated_hits = _validate_hits_list(hits)
        normalized_hits = [_normalize_hit(h) for h in validated_hits]

        sections: list[str] = []
        citations: list[Citation] = []

        cleaned_query = query.strip() if isinstance(query, str) else ""
        fallback_msg = "No relevant study material found."

        if cleaned_query:
            max_header_len = max(0, self.max_context_chars - len(fallback_msg) - 2)
            raw_query_section = f"Query:\n{cleaned_query}"
            query_section = _fit_text_to_budget(raw_query_section, max_header_len)
            if query_section:
                sections.append(query_section)

        current_len = sum(len(s) for s in sections) + (2 * max(0, len(sections) - 1))
        if current_len > self.max_context_chars:
            raise ContextBuilderError("Initial query header exceeded max_context_chars.")

        included = 0
        dropped = 0

        for hit in normalized_hits:
            citation_idx = included + 1
            block = self._format_source_block(citation_idx, hit)
            sep_len = 2 if sections else 0

            if current_len + sep_len + len(block) > self.max_context_chars:
                dropped += 1
                continue

            sections.append(block)
            current_len += sep_len + len(block)
            included += 1
            citations.append(
                Citation(
                    citation_index=citation_idx,
                    document_id=hit.document_id,
                    page_number=hit.page_number,
                    chunk_index=hit.chunk_index,
                    section_title=hit.section_title,
                    content_type=hit.content_type,
                    score=hit.score,
                )
            )

        if included == 0:
            bounded_fallback = _fit_text_to_budget(
                fallback_msg,
                max(0, self.max_context_chars - current_len - (2 if sections else 0)),
            )
            if bounded_fallback:
                sections.append(bounded_fallback)

        context_text = "\n\n".join(sections)
        if len(context_text) > self.max_context_chars:
            raise ContextBuilderError("Assembled context unexpectedly exceeded max_context_chars.")

        built = BuiltContext(
            context_text=context_text,
            citations=citations,
            included_hits_count=included,
            dropped_hits_count=dropped,
        )
        return built.to_dict() if as_dict else built

    def build_quiz_verification_context(
        self,
        claim_or_question: str,
        hits: list[SearchHit | dict[str, Any]],
        as_dict: bool = False,
    ) -> BuiltContext | dict[str, Any]:
        """
        Format evidence specifically for verifying a quiz question, option, or answer claim
        against source text and tables without silently truncating source blocks.
        """
        if not isinstance(claim_or_question, str) or not claim_or_question.strip():
            raise ValueError("claim_or_question must be a non-empty string.")

        validated_hits = _validate_hits_list(hits)
        normalized_hits = [_normalize_hit(h) for h in validated_hits]

        no_evidence_msg = "No supporting source chunks retrieved."
        raw_intro = (
            "Quiz Verification Evidence\n"
            f"Claim/Question Under Check: {claim_or_question.strip()}\n"
            "Verify accuracy strictly against the cited sources below (paying special attention to tables, "
            "exact definitions, numbers, and formulas)."
        )
        max_intro_len = max(0, self.max_context_chars - len(no_evidence_msg) - 2)
        intro = _fit_text_to_budget(raw_intro, max_intro_len)

        sections: list[str] = [intro] if intro else []
        citations: list[Citation] = []
        current_len = sum(len(s) for s in sections) + (2 * max(0, len(sections) - 1))
        if current_len > self.max_context_chars:
            raise ContextBuilderError("Quiz verification header exceeded max_context_chars.")

        included = 0
        dropped = 0

        for hit in normalized_hits:
            citation_idx = included + 1
            block = self._format_source_block(citation_idx, hit)
            sep_len = 2 if sections else 0

            if current_len + sep_len + len(block) > self.max_context_chars:
                dropped += 1
                continue

            sections.append(block)
            current_len += sep_len + len(block)
            included += 1
            citations.append(
                Citation(
                    citation_index=citation_idx,
                    document_id=hit.document_id,
                    page_number=hit.page_number,
                    chunk_index=hit.chunk_index,
                    section_title=hit.section_title,
                    content_type=hit.content_type,
                    score=hit.score,
                )
            )

        if included == 0:
            bounded_msg = _fit_text_to_budget(
                no_evidence_msg,
                max(0, self.max_context_chars - current_len - (2 if sections else 0)),
            )
            if bounded_msg:
                sections.append(bounded_msg)

        context_text = "\n\n".join(sections)
        if len(context_text) > self.max_context_chars:
            raise ContextBuilderError("Assembled verification context unexpectedly exceeded max_context_chars.")

        built = BuiltContext(
            context_text=context_text,
            citations=citations,
            included_hits_count=included,
            dropped_hits_count=dropped,
        )
        return built.to_dict() if as_dict else built