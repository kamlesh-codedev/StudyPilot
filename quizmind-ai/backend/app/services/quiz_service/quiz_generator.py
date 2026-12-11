from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Callable, Iterable, Sequence


LLMJsonCaller = Callable[[str, str], dict[str, Any] | str]

SUPPORTED_QUESTION_TYPES = ("mcq", "true_false", "short_answer")


class QuizGenerationError(Exception):
    """Base error raised when quiz generation fails or receives invalid inputs/outputs."""


class InvalidQuizResponseError(QuizGenerationError):
    """Raised when the LLM returns malformed or non-conforming quiz JSON."""


@dataclass(frozen=True)
class QuizGeneratorConfig:
    """Configuration for quiz generation, question types, and duplicate filtering."""

    default_num_questions: int = 5
    max_num_questions: int = 20
    allowed_question_types: tuple[str, ...] = SUPPORTED_QUESTION_TYPES
    max_chunk_chars: int = 900
    max_total_context_chars: int = 12_000
    similarity_threshold: float = 0.78

    def __post_init__(self) -> None:
        for field_name, val in (
            ("default_num_questions", self.default_num_questions),
            ("max_num_questions", self.max_num_questions),
            ("max_chunk_chars", self.max_chunk_chars),
            ("max_total_context_chars", self.max_total_context_chars),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {val!r}.")

        if self.default_num_questions > self.max_num_questions:
            raise ValueError(
                f"default_num_questions ({self.default_num_questions}) cannot exceed "
                f"max_num_questions ({self.max_num_questions})."
            )

        if self.max_chunk_chars > self.max_total_context_chars:
            raise ValueError(
                f"max_chunk_chars ({self.max_chunk_chars}) cannot exceed "
                f"max_total_context_chars ({self.max_total_context_chars})."
            )

        if not self.allowed_question_types:
            raise ValueError("allowed_question_types cannot be empty.")

        invalid_types = [
            qt for qt in self.allowed_question_types if qt not in SUPPORTED_QUESTION_TYPES
        ]
        if invalid_types:
            raise ValueError(
                f"Unsupported question types in allowed_question_types: {invalid_types}."
            )

        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError(
                f"similarity_threshold must be between 0.0 and 1.0, got {self.similarity_threshold!r}."
            )


@dataclass
class TopicChunk:
    """Topic-specific chunk supplied exclusively for generating quiz questions."""

    chunk_index: int | None
    content: str
    section_title: str | None = None
    document_id: int | str | None = None
    score: float | None = None

    @staticmethod
    def _parse_score(raw_score: Any) -> float | None:
        if raw_score is None or isinstance(raw_score, bool):
            return None
        try:
            parsed = float(raw_score)
        except (TypeError, ValueError):
            return None
        if math.isnan(parsed) or math.isinf(parsed):
            return None
        return parsed

    @classmethod
    def from_raw(cls, raw: "TopicChunk | dict[str, Any]") -> "TopicChunk":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise QuizGenerationError(f"Invalid chunk item type: {type(raw).__name__}.")

        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        raw_idx = raw.get("chunk_index", meta.get("chunk_index"))
        chunk_index: int | None = None
        if raw_idx is not None and not isinstance(raw_idx, bool):
            try:
                chunk_index = int(raw_idx)
            except (TypeError, ValueError):
                chunk_index = None

        doc_id = raw.get("document_id", meta.get("document_id"))
        section = raw.get("section_title") or raw.get("section") or meta.get("section_title")
        content = str(raw.get("content") or raw.get("text") or "").strip()
        raw_score = raw.get("score", raw.get("similarity", meta.get("score")))
        score = cls._parse_score(raw_score)

        return cls(
            chunk_index=chunk_index,
            content=content,
            section_title=str(section).strip() if section else None,
            document_id=doc_id,
            score=score,
        )


@dataclass
class QuizQuestion:
    """Validated structured quiz item."""

    question_id: str
    question_type: str
    question: str
    options: list[str]
    correct_answer: str
    explanation: str
    source_chunk_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question_type": self.question_type,
            "question": self.question,
            "options": self.options,
            "correct_answer": self.correct_answer,
            "explanation": self.explanation,
            "source_chunk_indices": self.source_chunk_indices,
        }


class QuizGenerator:
    """Generates structured, non-duplicate quiz items strictly from topic chunks."""

    def __init__(
        self,
        llm_caller: LLMJsonCaller,
        config: QuizGeneratorConfig | None = None,
    ) -> None:
        self._llm_caller = llm_caller
        self._config = config or QuizGeneratorConfig()

    def generate(
        self,
        document_id: int | str,
        topic: str | dict[str, Any],
        chunks: Iterable[TopicChunk | dict[str, Any]],
        num_questions: int | None = None,
        question_types: Sequence[str] | None = None,
        existing_questions: Sequence[str | dict[str, Any]] | None = None,
        difficulty: str | None = None,
    ) -> dict[str, Any]:
        if document_id is None or str(document_id).strip() == "":
            raise QuizGenerationError("document_id is required.")

        topic_id, topic_name, topic_desc = self._normalize_topic(topic)
        if not topic_name:
            raise QuizGenerationError("topic name is required to generate a quiz.")

        target_count = self._resolve_num_questions(num_questions)
        active_types = self._resolve_question_types(question_types)
        if difficulty is not None:
            difficulty = difficulty.strip().lower()
            if difficulty not in {"easy", "medium", "hard"}:
                raise QuizGenerationError(
                    "difficulty must be easy, medium, or hard."
                )

        normalized_chunks = self._prepare_chunks(document_id=document_id, chunks=chunks)
        if not normalized_chunks:
            raise QuizGenerationError(
                f"No valid topic-specific chunks provided for document {document_id!r}."
            )

        allowed_chunk_indices = {
            c.chunk_index for c in normalized_chunks if c.chunk_index is not None
        }
        context_payload = self._build_context_payload(normalized_chunks)

        seen_prompts: list[str] = self._extract_existing_prompts(existing_questions)

        system_prompt = (
            "You are an accurate academic quiz generator. "
            "Create questions strictly grounded in the provided topic-specific chunks. "
            "Do not invent facts outside the provided chunks. "
            "Avoid repeating questions or testing the exact same phrasing as prior questions. "
            "Respond strictly with a JSON object containing a 'questions' list."
        )
        user_prompt = (
            f"Document ID: {document_id}\n"
            f"Topic: {topic_name}\n"
            f"Topic Description: {topic_desc or 'N/A'}\n"
            f"Difficulty: {difficulty or 'balanced'}\n"
            f"Target Question Count: {target_count}\n"
            f"Allowed Question Types: {list(active_types)}\n"
            f"Avoid Duplicate Questions Similar To: {json.dumps(seen_prompts, ensure_ascii=False)}\n\n"
            "Rules per question type:\n"
            "- 'mcq': provide exactly 4 distinct options in 'options', and 'correct_answer' must match one option verbatim.\n"
            "- 'true_false': provide options ['True', 'False'], and 'correct_answer' must be 'True' or 'False'.\n"
            "- 'short_answer': provide 'options': [], and 'correct_answer' as a concise, accurate answer.\n"
            "Each item in 'questions' must include:\n"
            "- question_type: one of the allowed question types\n"
            "- question: clear question prompt\n"
            "- options: list of strings\n"
            "- correct_answer: string\n"
            "- explanation: brief explanation referencing the supporting chunk evidence\n"
            "- source_chunk_indices: non-empty list of integer chunk_index values from the supplied chunks\n\n"
            f"Topic Chunks JSON:\n{json.dumps(context_payload, ensure_ascii=False)}"
        )

        parsed = self._invoke_json(system_prompt, user_prompt)
        raw_questions = parsed.get("questions")
        if not isinstance(raw_questions, list):
            raise InvalidQuizResponseError("Expected 'questions' list in quiz generation response.")

        validated_questions: list[QuizQuestion] = []
        for raw_q in raw_questions:
            if len(validated_questions) >= target_count:
                break
            item = self._validate_and_normalize_question(
                raw_q=raw_q,
                question_number=len(validated_questions) + 1,
                active_types=active_types,
                allowed_chunk_indices=allowed_chunk_indices,
                seen_prompts=seen_prompts,
            )
            if item is not None:
                validated_questions.append(item)
                seen_prompts.append(item.question)

        return {
            "document_id": document_id,
            "topic_id": topic_id,
            "topic_name": topic_name,
            "question_count": len(validated_questions),
            "questions": [q.to_dict() for q in validated_questions],
        }

    @staticmethod
    def _normalize_topic(topic: str | dict[str, Any]) -> tuple[str | None, str, str]:
        if isinstance(topic, dict):
            topic_id_raw = topic.get("topic_id") or topic.get("id")
            topic_id = str(topic_id_raw).strip() if topic_id_raw is not None else None
            name = str(
                topic.get("topic_name")
                or topic.get("name")
                or topic.get("topic")
                or ""
            ).strip()
            desc = str(topic.get("description") or "").strip()
            return topic_id, name, desc

        return None, str(topic or "").strip(), ""

    def _resolve_num_questions(self, num_questions: int | None) -> int:
        count = self._config.default_num_questions if num_questions is None else num_questions
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise QuizGenerationError(
                f"num_questions must be a positive integer, got {count!r}."
            )
        return min(count, self._config.max_num_questions)

    def _resolve_question_types(self, question_types: Sequence[str] | None) -> tuple[str, ...]:
        if question_types is None:
            return self._config.allowed_question_types

        normalized: list[str] = []
        seen: set[str] = set()
        for qt in question_types:
            val = str(qt).strip().lower()
            if val not in SUPPORTED_QUESTION_TYPES:
                raise QuizGenerationError(f"Unsupported question_type requested: {qt!r}.")
            if val not in self._config.allowed_question_types:
                raise QuizGenerationError(
                    f"Question type {val!r} is not allowed by QuizGeneratorConfig."
                )
            if val not in seen:
                seen.add(val)
                normalized.append(val)

        if not normalized:
            raise QuizGenerationError("At least one valid question_type must be specified.")
        return tuple(normalized)

    def _prepare_chunks(
        self,
        document_id: int | str,
        chunks: Iterable[TopicChunk | dict[str, Any]],
    ) -> list[TopicChunk]:
        target_doc_id = str(document_id)
        prepared: list[TopicChunk] = []

        for raw in chunks:
            chunk = TopicChunk.from_raw(raw)
            if not chunk.content:
                continue
            if chunk.document_id is None or str(chunk.document_id) != target_doc_id:
                continue
            prepared.append(chunk)

        return prepared

    def _build_context_payload(self, chunks: Sequence[TopicChunk]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        used_chars = 0

        for chunk in chunks:
            cleaned = " ".join(chunk.content.split())
            snippet = cleaned[: self._config.max_chunk_chars]
            if len(cleaned) > self._config.max_chunk_chars:
                snippet = snippet.rstrip() + "..."

            entry = {
                "chunk_index": chunk.chunk_index,
                "section_title": chunk.section_title or "General",
                "content": snippet,
            }
            serialized = json.dumps(entry, ensure_ascii=False)
            if used_chars + len(serialized) > self._config.max_total_context_chars:
                break

            payload.append(entry)
            used_chars += len(serialized)

        return payload

    @staticmethod
    def _extract_existing_prompts(
        existing_questions: Sequence[str | dict[str, Any]] | None,
    ) -> list[str]:
        if not existing_questions:
            return []
        prompts: list[str] = []
        for item in existing_questions:
            if isinstance(item, str) and item.strip():
                prompts.append(item.strip())
            elif isinstance(item, dict):
                q_text = str(item.get("question") or item.get("prompt") or "").strip()
                if q_text:
                    prompts.append(q_text)
        return prompts

    def _validate_and_normalize_question(
        self,
        raw_q: Any,
        question_number: int,
        active_types: tuple[str, ...],
        allowed_chunk_indices: set[int],
        seen_prompts: Sequence[str],
    ) -> QuizQuestion | None:
        if not isinstance(raw_q, dict):
            return None

        q_type = str(raw_q.get("question_type") or raw_q.get("type") or "").strip().lower()
        if q_type not in active_types:
            return None

        question_text = str(raw_q.get("question") or raw_q.get("prompt") or "").strip()
        answer = str(raw_q.get("correct_answer") or raw_q.get("answer") or "").strip()
        explanation = str(raw_q.get("explanation") or "").strip()

        if not question_text or not answer:
            return None

        if self._is_duplicate_prompt(question_text, seen_prompts):
            return None

        source_indices: list[int] = []
        raw_sources = raw_q.get("source_chunk_indices") or raw_q.get("chunk_indices") or []
        if isinstance(raw_sources, list):
            seen_idx: set[int] = set()
            for val in raw_sources:
                if isinstance(val, bool):
                    continue
                try:
                    idx_val = int(val)
                except (TypeError, ValueError):
                    continue
                if idx_val in allowed_chunk_indices and idx_val not in seen_idx:
                    seen_idx.add(idx_val)
                    source_indices.append(idx_val)
        source_indices.sort()

        if not source_indices:
            return None

        raw_options = raw_q.get("options")
        options_list = (
            [str(opt).strip() for opt in raw_options if str(opt).strip()]
            if isinstance(raw_options, list)
            else []
        )

        if q_type == "mcq":
            dedup_opts: list[str] = []
            seen_opts: set[str] = set()
            for opt in options_list:
                key = opt.lower()
                if key not in seen_opts:
                    seen_opts.add(key)
                    dedup_opts.append(opt)
            if len(dedup_opts) != 4:
                return None
            matched_answer = next(
                (opt for opt in dedup_opts if opt.lower() == answer.lower()),
                None,
            )
            if matched_answer is None:
                return None
            options = dedup_opts
            correct_answer = matched_answer

        elif q_type == "true_false":
            normalized_ans = answer.capitalize()
            if normalized_ans not in ("True", "False"):
                return None
            options = ["True", "False"]
            correct_answer = normalized_ans

        else:  # short_answer
            options = []
            correct_answer = answer

        return QuizQuestion(
            question_id=f"Q{question_number}",
            question_type=q_type,
            question=question_text,
            options=options,
            correct_answer=correct_answer,
            explanation=explanation,
            source_chunk_indices=source_indices,
        )

    def _is_duplicate_prompt(self, candidate: str, existing: Sequence[str]) -> bool:
        cand_norm = self._normalize_text(candidate)
        cand_tokens = set(cand_norm.split())
        if not cand_tokens:
            return True

        for prev in existing:
            prev_norm = self._normalize_text(prev)
            if cand_norm == prev_norm:
                return True
            prev_tokens = set(prev_norm.split())
            if not prev_tokens:
                continue
            union_size = len(cand_tokens | prev_tokens)
            if union_size == 0:
                continue
            jaccard = len(cand_tokens & prev_tokens) / union_size
            if jaccard >= self._config.similarity_threshold:
                return True

        return False

    @staticmethod
    def _normalize_text(text: str) -> str:
        lowered = text.lower()
        cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
        return " ".join(cleaned.split())

    def _invoke_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        raw_response = self._llm_caller(system_prompt, user_prompt)
        if isinstance(raw_response, dict):
            return raw_response

        text = str(raw_response).strip()
        if not text:
            raise InvalidQuizResponseError("LLM returned an empty response.")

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
            raise InvalidQuizResponseError(
                f"LLM quiz response is not valid JSON: {exc.msg}"
            ) from exc

        if not isinstance(loaded, dict):
            raise InvalidQuizResponseError(
                f"Expected top-level JSON object, got {type(loaded).__name__}."
            )

        return loaded