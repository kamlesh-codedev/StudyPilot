from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable, Iterable, Sequence


LLMJsonCaller = Callable[[str, str], dict[str, Any] | str]


class TopicAnalysisError(Exception):
    """Base error raised when topic analysis encounters an invalid state or output."""


class InvalidLLMResponseError(TopicAnalysisError):
    """Raised when the LLM returns malformed or non-conforming JSON."""


@dataclass(frozen=True)
class TopicAnalyzerConfig:
    """Validated budget and output controls for single-pass and hierarchical analysis."""

    max_chars_per_batch: int = 12_000
    max_snippet_chars: int = 600
    hierarchical_threshold_chars: int = 14_000
    max_merge_input_chars: int = 14_000
    max_topics: int = 12
    max_merge_iterations: int = 5
    raise_on_merge_stall: bool = False

    def __post_init__(self) -> None:
        positive_fields = (
            ("max_chars_per_batch", self.max_chars_per_batch),
            ("max_snippet_chars", self.max_snippet_chars),
            ("hierarchical_threshold_chars", self.hierarchical_threshold_chars),
            ("max_merge_input_chars", self.max_merge_input_chars),
            ("max_topics", self.max_topics),
            ("max_merge_iterations", self.max_merge_iterations),
        )
        for field_name, value in positive_fields:
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}.")

        if self.max_snippet_chars > self.max_chars_per_batch:
            raise ValueError(
                f"max_snippet_chars ({self.max_snippet_chars}) cannot exceed "
                f"max_chars_per_batch ({self.max_chars_per_batch})."
            )

        if self.max_merge_input_chars < self.max_chars_per_batch // 2:
            raise ValueError(
                f"max_merge_input_chars ({self.max_merge_input_chars}) is too small relative to "
                f"max_chars_per_batch ({self.max_chars_per_batch})."
            )


@dataclass
class DocumentChunkInput:
    """Normalized chunk representation passed into TopicAnalyzer."""

    chunk_index: int
    content: str
    section_title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(
        cls,
        raw: "DocumentChunkInput | dict[str, Any]",
        fallback_idx: int,
    ) -> "DocumentChunkInput":
        if isinstance(raw, cls):
            return raw

        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        idx = raw.get(
            "chunk_index",
            raw.get("index", meta.get("chunk_index", fallback_idx)),
        )
        section = (
            raw.get("section_title")
            or raw.get("section")
            or meta.get("section_title")
            or meta.get("section")
        )
        content = raw.get("content") or raw.get("text") or ""

        merged_meta = dict(meta)
        for key in (
            "chunk_id",
            "document_id",
            "content_type",
            "block_type",
            "page",
            "page_number",
            "score",
            "similarity",
        ):
            if key in raw and key not in merged_meta:
                merged_meta[key] = raw[key]

        return cls(
            chunk_index=int(idx),
            content=str(content),
            section_title=str(section).strip() if section else None,
            metadata=merged_meta,
        )

    def to_prompt_payload(self, max_snippet_chars: int) -> dict[str, Any]:
        cleaned = " ".join(self.content.split())
        if len(cleaned) > max_snippet_chars:
            snippet = cleaned[:max_snippet_chars].rstrip() + "..."
        else:
            snippet = cleaned

        payload: dict[str, Any] = {
            "chunk_index": self.chunk_index,
            "section_title": self.section_title or "General",
            "content": snippet,
        }
        if "content_type" in self.metadata:
            payload["content_type"] = self.metadata["content_type"]
        if "page" in self.metadata:
            payload["page"] = self.metadata["page"]
        return payload


class TopicAnalyzer:
    """Domain service that identifies distinct, high-value study topics from document chunks."""

    def __init__(
        self,
        llm_caller: LLMJsonCaller,
        config: TopicAnalyzerConfig | None = None,
    ) -> None:
        self._llm_caller = llm_caller
        self._config = config or TopicAnalyzerConfig()

    def analyze(
        self,
        document_id: int | str,
        chunks: Iterable[DocumentChunkInput | dict[str, Any]],
    ) -> dict[str, Any]:
        normalized_chunks = [
            DocumentChunkInput.from_raw(item, idx) for idx, item in enumerate(chunks)
        ]
        normalized_chunks.sort(key=lambda c: c.chunk_index)

        if not normalized_chunks:
            return {"document_id": document_id, "topics": []}

        valid_indices = {c.chunk_index for c in normalized_chunks}
        total_payload_chars = sum(
            len(json.dumps(c.to_prompt_payload(self._config.max_snippet_chars), ensure_ascii=False))
            for c in normalized_chunks
        )

        if total_payload_chars <= self._config.hierarchical_threshold_chars:
            raw_topics = self._extract_topics_from_batch(normalized_chunks)
        else:
            batches = self._build_batches(normalized_chunks)
            batch_topic_sets: list[list[dict[str, Any]]] = []
            for batch in batches:
                extracted = self._extract_topics_from_batch(batch)
                sanitized_batch_topics = self._sanitize_topics(
                    extracted,
                    allowed_indices={c.chunk_index for c in batch},
                    assign_sequential_ids=False,
                )
                batch_topic_sets.append(sanitized_batch_topics)

            raw_topics = self._merge_topic_batches(batch_topic_sets)

        final_topics = self._sanitize_topics(
            raw_topics,
            allowed_indices=valid_indices,
            assign_sequential_ids=True,
        )[: self._config.max_topics]

        return {
            "document_id": document_id,
            "topics": final_topics,
        }

    def _build_batches(
        self, chunks: Sequence[DocumentChunkInput]
    ) -> list[list[DocumentChunkInput]]:
        batches: list[list[DocumentChunkInput]] = []
        current_batch: list[DocumentChunkInput] = []
        current_chars = 0

        for chunk in chunks:
            payload_str = json.dumps(
                chunk.to_prompt_payload(self._config.max_snippet_chars),
                ensure_ascii=False,
            )
            item_chars = len(payload_str)

            if current_batch and (current_chars + item_chars > self._config.max_chars_per_batch):
                batches.append(current_batch)
                current_batch = [chunk]
                current_chars = item_chars
            else:
                current_batch.append(chunk)
                current_chars += item_chars

        if current_batch:
            batches.append(current_batch)

        return batches

    def _extract_topics_from_batch(
        self, batch: Sequence[DocumentChunkInput]
    ) -> list[dict[str, Any]]:
        payload = [
            c.to_prompt_payload(self._config.max_snippet_chars) for c in batch
        ]
        system_prompt = (
            "You are a curriculum and study-notes analyzer. "
            "Identify distinct, important study topics covered in the provided document chunks. "
            "Only use chunk_index values that appear in the input. "
            "Respond strictly as a JSON object with a top-level 'topics' list."
        )
        user_prompt = (
            "Extract distinct, important topics from these chunks.\n"
            "Each item in 'topics' must have:\n"
            "- topic_name: concise topic title\n"
            "- description: 1-2 sentence summary of what the topic covers\n"
            "- section_titles: list of relevant section titles\n"
            "- chunk_indices: sorted list of relevant integer chunk_index values from the input\n"
            "- importance: float from 0.0 to 1.0 indicating study/exam importance\n\n"
            f"Chunks JSON:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        parsed = self._invoke_json(system_prompt, user_prompt)
        topics = parsed.get("topics")
        if not isinstance(topics, list):
            raise InvalidLLMResponseError("Expected 'topics' list in topic extraction response.")
        return topics

    def _merge_topic_batches(
        self, batch_topic_sets: Sequence[Sequence[dict[str, Any]]]
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for batch_idx, topics in enumerate(batch_topic_sets):
            for t in topics:
                candidates.append(
                    {
                        "candidate_id": f"C_{batch_idx}_{len(candidates)}",
                        "topic_name": t["topic_name"],
                        "description": t["description"],
                        "section_titles": list(t["section_titles"]),
                        "chunk_indices": list(t["chunk_indices"]),
                        "importance": t["importance"],
                    }
                )

        if not candidates:
            return []

        system_prompt = (
            "You consolidate candidate study topics extracted from different parts of a document. "
            "Merge duplicate or overlapping topics into unified, non-overlapping topics. "
            "Only include chunk_indices that exist in the input candidates being merged. "
            "Respond strictly as a JSON object with a top-level 'topics' list."
        )

        working_items = candidates
        stalled_iterations = 0

        for _iteration in range(self._config.max_merge_iterations):
            groups = self._chunk_json_items(working_items, self._config.max_merge_input_chars)
            if len(groups) == 1 and len(working_items) <= self._config.max_topics:
                break

            next_items: list[dict[str, Any]] = []
            for group_idx, group in enumerate(groups):
                allowed_group_indices: set[int] = set()
                for item in group:
                    for c_idx in item.get("chunk_indices", []):
                        allowed_group_indices.add(int(c_idx))

                compact_group = [
                    {
                        "topic_name": item["topic_name"],
                        "description": item["description"],
                        "section_titles": item["section_titles"],
                        "chunk_indices": item["chunk_indices"],
                        "importance": item["importance"],
                    }
                    for item in group
                ]
                user_prompt = (
                    "Consolidate these candidate topics into distinct, important topics.\n"
                    "Do NOT invent or attach chunk_indices outside the input candidates.\n"
                    "Each item in 'topics' must have:\n"
                    "- topic_name: concise topic title\n"
                    "- description: clear 1-2 sentence summary\n"
                    "- section_titles: deduplicated list of relevant section titles\n"
                    "- chunk_indices: deduplicated sorted list of integer chunk indices from the candidates\n"
                    "- importance: float from 0.0 to 1.0\n\n"
                    f"Candidate Topics JSON:\n{json.dumps(compact_group, ensure_ascii=False)}"
                )
                parsed = self._invoke_json(system_prompt, user_prompt)
                raw_group_topics = parsed.get("topics")
                if not isinstance(raw_group_topics, list):
                    raise InvalidLLMResponseError(
                        "Expected 'topics' list in topic merge response."
                    )

                sanitized_group_topics = self._sanitize_topics(
                    raw_group_topics,
                    allowed_indices=allowed_group_indices,
                    assign_sequential_ids=False,
                )
                for m_idx, merged_topic in enumerate(sanitized_group_topics):
                    next_items.append(
                        {
                            "candidate_id": f"M_{_iteration}_{group_idx}_{m_idx}",
                            "topic_name": merged_topic["topic_name"],
                            "description": merged_topic["description"],
                            "section_titles": merged_topic["section_titles"],
                            "chunk_indices": merged_topic["chunk_indices"],
                            "importance": merged_topic["importance"],
                        }
                    )

            if not next_items:
                if self._config.raise_on_merge_stall:
                    raise TopicAnalysisError("Topic merge iteration produced no valid topics.")
                return working_items

            if len(next_items) >= len(working_items) and len(groups) > 1:
                stalled_iterations += 1
            else:
                stalled_iterations = 0

            working_items = next_items

            if len(groups) == 1:
                break

            if stalled_iterations >= 2:
                if self._config.raise_on_merge_stall:
                    raise TopicAnalysisError(
                        "Topic merge failed to reduce candidate count across iterations."
                    )
                break

        return working_items

    def _chunk_json_items(
        self, items: Sequence[dict[str, Any]], max_chars: int
    ) -> list[list[dict[str, Any]]]:
        groups: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_chars = 0

        for item in items:
            serialized = json.dumps(item, ensure_ascii=False)
            size = len(serialized)
            if current and (current_chars + size > max_chars):
                groups.append(current)
                current = [item]
                current_chars = size
            else:
                current.append(item)
                current_chars += size

        if current:
            groups.append(current)
        return groups

    def _sanitize_topics(
        self,
        raw_topics: Sequence[Any],
        allowed_indices: set[int],
        assign_sequential_ids: bool,
    ) -> list[dict[str, Any]]:
        cleaned_topics: list[dict[str, Any]] = []

        for idx, raw in enumerate(raw_topics):
            if not isinstance(raw, dict):
                continue

            topic_name = str(raw.get("topic_name") or "").strip()
            if not topic_name:
                continue

            description = str(raw.get("description") or "").strip()

            raw_sections = raw.get("section_titles")
            sections: list[str] = []
            if isinstance(raw_sections, list):
                seen_sec: set[str] = set()
                for sec in raw_sections:
                    s = str(sec).strip()
                    if s and s not in seen_sec:
                        seen_sec.add(s)
                        sections.append(s)

            raw_indices = raw.get("chunk_indices")
            valid_chunk_idxs: list[int] = []
            if isinstance(raw_indices, list):
                seen_idx: set[int] = set()
                for val in raw_indices:
                    try:
                        parsed_idx = int(val)
                    except (TypeError, ValueError):
                        continue
                    if parsed_idx in allowed_indices and parsed_idx not in seen_idx:
                        seen_idx.add(parsed_idx)
                        valid_chunk_idxs.append(parsed_idx)
            valid_chunk_idxs.sort()

            if not valid_chunk_idxs:
                continue

            importance = self._clamp_score(raw.get("importance", 0.5))
            topic_id = (
                f"T{len(cleaned_topics) + 1}"
                if assign_sequential_ids
                else str(raw.get("topic_id") or f"B_T{idx + 1}")
            )

            cleaned_topics.append(
                {
                    "topic_id": topic_id,
                    "topic_name": topic_name,
                    "description": description,
                    "section_titles": sections,
                    "chunk_indices": valid_chunk_idxs,
                    "importance": importance,
                }
            )

        cleaned_topics.sort(key=lambda t: (-t["importance"], t["chunk_indices"][0]))

        if assign_sequential_ids:
            for pos, topic in enumerate(cleaned_topics, start=1):
                topic["topic_id"] = f"T{pos}"

        return cleaned_topics

    @staticmethod
    def _clamp_score(value: Any) -> float:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 0.5
        if math.isnan(num) or math.isinf(num):
            return 0.5
        return round(max(0.0, min(1.0, num)), 4)

    def _invoke_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        raw_response = self._llm_caller(system_prompt, user_prompt)
        if isinstance(raw_response, dict):
            return raw_response

        text = str(raw_response).strip()
        if not text:
            raise InvalidLLMResponseError("LLM returned an empty response.")

        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        try:
            loaded = json.loads(text)
        except json.JSONDecodeError as exc:
            raise InvalidLLMResponseError(
                f"LLM response is not valid JSON: {exc.msg}"
            ) from exc

        if not isinstance(loaded, dict):
            raise InvalidLLMResponseError(
                f"Expected top-level JSON object, got {type(loaded).__name__}."
            )

        return loaded