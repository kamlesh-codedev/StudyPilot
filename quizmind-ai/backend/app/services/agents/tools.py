from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class RetrieverProtocol(Protocol):
    """Matches Retriever.retrieve() accepting section_title (singular) and document_id."""

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        document_id: int | str | None = None,
        section_title: str | None = None,
        **kwargs: Any,
    ) -> list[Any]: ...


@dataclass
class ControlledRetrievalTool:
    """Controlled retrieval tool scoped strictly to a single document_id."""

    retriever: RetrieverProtocol
    default_top_k: int = 6
    max_top_k: int = 20

    def __post_init__(self) -> None:
        for name, val in (
            ("default_top_k", self.default_top_k),
            ("max_top_k", self.max_top_k),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}.")

        if self.default_top_k > self.max_top_k:
            raise ValueError(
                f"default_top_k ({self.default_top_k}) cannot exceed "
                f"max_top_k ({self.max_top_k})."
            )

    def run(
        self,
        document_id: int | str,
        selected_topic: str | dict[str, Any],
        section_titles: list[str] | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        if document_id is None or isinstance(document_id, bool) or str(document_id).strip() == "":
            raise ValueError("document_id is required and cannot be empty.")

        topic_name, topic_desc, merged_sections = self._normalize_topic_inputs(
            selected_topic=selected_topic,
            section_titles=section_titles,
        )
        if not topic_name:
            raise ValueError("selected_topic must specify a non-empty topic.")

        effective_k = self._resolve_top_k(top_k)
        query = self._build_query(topic_name, topic_desc, merged_sections)

        raw_hits = self._invoke_retriever(
            document_id=document_id,
            query=query,
            top_k=effective_k,
            section_titles=merged_sections,
        )

        scoped_chunks = self._filter_to_document(
            raw_hits=raw_hits,
            document_id=document_id,
            preferred_sections=merged_sections,
        )

        # Retry unfiltered by section_title if section-scoped hits were empty or
        # completely filtered out by document_id isolation.
        if not scoped_chunks and merged_sections:
            fallback_hits = self.retriever.retrieve(
                query=query,
                top_k=effective_k,
                document_id=document_id,
                section_title=None,
            )
            scoped_chunks = self._filter_to_document(
                raw_hits=fallback_hits,
                document_id=document_id,
                preferred_sections=merged_sections,
            )

        return {
            "document_id": document_id,
            "topic": topic_name,
            "section_titles": merged_sections,
            "chunks": scoped_chunks[:effective_k],
        }

    def _normalize_topic_inputs(
        self,
        selected_topic: str | dict[str, Any],
        section_titles: list[str] | None,
    ) -> tuple[str, str, list[str]]:
        sections: list[str] = []
        seen: set[str] = set()

        def _add_sections(items: Any) -> None:
            if not isinstance(items, list):
                return
            for item in items:
                s = str(item).strip()
                if s and s not in seen:
                    seen.add(s)
                    sections.append(s)

        if isinstance(selected_topic, dict):
            name = str(
                selected_topic.get("topic_name")
                or selected_topic.get("name")
                or selected_topic.get("topic")
                or ""
            ).strip()
            desc = str(selected_topic.get("description") or "").strip()
            _add_sections(selected_topic.get("section_titles"))
        else:
            name = str(selected_topic or "").strip()
            desc = ""

        _add_sections(section_titles)
        return name, desc, sections

    def _resolve_top_k(self, top_k: int | None) -> int:
        k = self.default_top_k if top_k is None else top_k
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {k!r}.")
        return min(k, self.max_top_k)

    @staticmethod
    def _build_query(topic_name: str, description: str, sections: list[str]) -> str:
        parts = [f"Topic: {topic_name}"]
        if description:
            parts.append(f"Summary: {description}")
        if sections:
            parts.append(f"Sections: {', '.join(sections)}")
        return " | ".join(parts)

    def _invoke_retriever(
        self,
        document_id: int | str,
        query: str,
        top_k: int,
        section_titles: list[str],
    ) -> list[Any]:
        if not section_titles:
            return self.retriever.retrieve(
                query=query,
                top_k=top_k,
                document_id=document_id,
                section_title=None,
            )

        per_section_k = max(1, (top_k + len(section_titles) - 1) // len(section_titles))
        collected_hits: list[Any] = []
        for section_name in section_titles:
            hits = self.retriever.retrieve(
                query=query,
                top_k=per_section_k,
                document_id=document_id,
                section_title=section_name,
            )
            if hits:
                collected_hits.extend(hits)

        return collected_hits

    @staticmethod
    def _extract_hit_dict(hit: Any) -> dict[str, Any] | None:
        if isinstance(hit, dict):
            return hit

        to_dict = getattr(hit, "to_dict", None)
        if callable(to_dict):
            try:
                converted = to_dict()
            except Exception:
                return None
            return converted if isinstance(converted, dict) else None

        try:
            raw_dict = vars(hit)
        except TypeError:
            return None

        return raw_dict if isinstance(raw_dict, dict) else None

    def _filter_to_document(
        self,
        raw_hits: list[Any],
        document_id: int | str,
        preferred_sections: list[str],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw_hits, list):
            raise TypeError(f"raw_hits must be a list, got {type(raw_hits).__name__}.")

        target_doc_id = str(document_id)
        preferred_set = {s.lower() for s in preferred_sections}
        matched: list[dict[str, Any]] = []
        seen_keys: set[tuple[Any, str]] = set()

        for hit in raw_hits:
            data = self._extract_hit_dict(hit)
            if data is None:
                continue

            raw_meta = data.get("metadata")
            meta = raw_meta if isinstance(raw_meta, dict) else {}
            hit_doc_id = data.get("document_id", meta.get("document_id"))

            if (
                hit_doc_id is None
                or isinstance(hit_doc_id, bool)
                or str(hit_doc_id).strip() == ""
                or str(hit_doc_id) != target_doc_id
            ):
                continue

            chunk_index = data.get("chunk_index", meta.get("chunk_index"))
            content = str(data.get("content") or data.get("text") or "")
            dedup_key = (chunk_index, content)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            section_title = (
                data.get("section_title")
                or data.get("section")
                or meta.get("section_title")
            )
            score = data.get("score", data.get("similarity", meta.get("score")))

            matched.append(
                {
                    "document_id": hit_doc_id,
                    "chunk_index": chunk_index,
                    "section_title": section_title,
                    "content": content,
                    "score": score,
                    "matches_section": bool(
                        section_title and str(section_title).strip().lower() in preferred_set
                    ),
                    "metadata": meta,
                }
            )

        if preferred_set:
            matched.sort(
                key=lambda item: (
                    0 if item["matches_section"] else 1,
                    -(float(item["score"]) if isinstance(item["score"], (int, float)) else 0.0),
                )
            )

        return matched