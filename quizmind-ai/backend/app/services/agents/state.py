from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any


SUPPORTED_QUESTION_TYPES = ("mcq", "true_false", "short_answer")

VALID_WORKFLOW_STATUSES = (
    "initialized",
    "topics_analyzed",
    "chunks_retrieved",
    "quiz_generated",
    "quiz_validated",
    "evaluated",
    "failed",
)


def _validate_positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


def _validate_unit_float(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a number between 0 and 1, got {value!r}.")
    num = float(value)
    if math.isnan(num) or math.isinf(num) or not (0.0 <= num <= 1.0):
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}.")
    return num


def _validate_question_types(question_types: Any) -> list[str]:
    if not isinstance(question_types, list) or not question_types:
        raise ValueError("question_types must be a non-empty list of supported types.")

    normalized: list[str] = []
    seen: set[str] = set()
    for qt in question_types:
        if not isinstance(qt, str) or not qt.strip():
            raise ValueError(f"Invalid question type entry: {qt!r}.")
        val = qt.strip().lower()
        if val not in SUPPORTED_QUESTION_TYPES:
            raise ValueError(
                f"Unsupported question type {qt!r}. Allowed: {SUPPORTED_QUESTION_TYPES}."
            )
        if val in seen:
            raise ValueError(f"Duplicate question type {val!r} in question_types.")
        seen.add(val)
        normalized.append(val)

    return normalized


def _validate_status(status: Any) -> str:
    if not isinstance(status, str) or status not in VALID_WORKFLOW_STATUSES:
        raise ValueError(
            f"Invalid workflow status {status!r}. Expected one of {VALID_WORKFLOW_STATUSES}."
        )
    return status


@dataclass
class QuizPreferences:
    """Student or workflow preferences controlling quiz generation and evaluation."""

    num_questions: int = 5
    question_types: list[str] = field(
        default_factory=lambda: ["mcq", "true_false", "short_answer"]
    )
    top_k: int = 6
    pass_threshold: float = 0.6

    def __post_init__(self) -> None:
        self.num_questions = _validate_positive_int("num_questions", self.num_questions)
        self.top_k = _validate_positive_int("top_k", self.top_k)
        self.pass_threshold = _validate_unit_float("pass_threshold", self.pass_threshold)
        self.question_types = _validate_question_types(self.question_types)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_questions": self.num_questions,
            "question_types": list(self.question_types),
            "top_k": self.top_k,
            "pass_threshold": self.pass_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "QuizPreferences":
        if not isinstance(data, dict):
            raise ValueError("Preferences payload must be a dictionary.")
        return cls(
            num_questions=data.get("num_questions", 5),
            question_types=data.get(
                "question_types", ["mcq", "true_false", "short_answer"]
            ),
            top_k=data.get("top_k", 6),
            pass_threshold=data.get("pass_threshold", 0.6),
        )


@dataclass
class QuizWorkflowState:
    """Shared workflow state across topic discovery, retrieval, generation, and evaluation."""

    document_id: int | str | None = None
    session_id: str | None = None
    status: str = "initialized"
    topics: list[dict[str, Any]] = field(default_factory=list)
    selected_topic: dict[str, Any] | None = None
    preferences: QuizPreferences = field(default_factory=QuizPreferences)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    generated_quiz: dict[str, Any] | None = None
    validation_report: dict[str, Any] | None = None
    asked_questions: list[dict[str, Any]] = field(default_factory=list)
    submissions: list[dict[str, Any]] = field(default_factory=list)
    evaluation_result: dict[str, Any] | None = None
    error: str | None = None
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self) -> None:
        self.status = _validate_status(self.status)
        if not isinstance(self.preferences, QuizPreferences):
            self.preferences = QuizPreferences.from_dict(self.preferences)

    def _set_status(self, new_status: str) -> None:
        self.status = _validate_status(new_status)

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def set_document(self, document_id: int | str) -> None:
        if document_id is None or isinstance(document_id, bool) or str(document_id).strip() == "":
            raise ValueError("document_id cannot be empty.")

        if self.document_id is None or str(self.document_id) != str(document_id):
            self.topics = []
            self.selected_topic = None
            self.retrieved_chunks = []
            self.generated_quiz = None
            self.validation_report = None
            self.asked_questions = []
            self.submissions = []
            self.evaluation_result = None
            self._set_status("initialized")

        self.document_id = document_id
        self.error = None
        self.touch()

    def set_topics(self, topics: list[dict[str, Any]]) -> None:
        if not isinstance(topics, list):
            raise ValueError("topics must be a list.")

        self.topics = [dict(t) for t in topics if isinstance(t, dict)]
        self.selected_topic = None
        self.retrieved_chunks = []
        self.generated_quiz = None
        self.validation_report = None
        self.asked_questions = []
        self.submissions = []
        self.evaluation_result = None
        self._set_status("topics_analyzed")
        self.error = None
        self.touch()

    def select_topic(self, topic: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(topic, dict):
            selected = dict(topic)
            topic_name = str(
                selected.get("topic_name") or selected.get("name") or ""
            ).strip()
        else:
            topic_name = str(topic or "").strip()
            selected = {"topic_name": topic_name, "section_titles": []}

        if not topic_name:
            raise ValueError("Selected topic must have a non-empty name.")

        topic_id = selected.get("topic_id")
        for discovered in self.topics:
            if topic_id and discovered.get("topic_id") == topic_id:
                merged = dict(discovered)
                merged.update({k: v for k, v in selected.items() if v is not None})
                selected = merged
                break
            if str(discovered.get("topic_name", "")).strip().lower() == topic_name.lower():
                merged = dict(discovered)
                merged.update({k: v for k, v in selected.items() if v is not None})
                selected = merged
                break

        self.selected_topic = selected
        self.retrieved_chunks = []
        self.generated_quiz = None
        self.validation_report = None
        self.asked_questions = []
        self.submissions = []
        self.evaluation_result = None
        self.error = None
        self.touch()
        return self.selected_topic

    def set_retrieved_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if self.document_id is None or str(self.document_id).strip() == "":
            raise ValueError("document_id must be set before storing retrieved chunks.")
        if not isinstance(chunks, list):
            raise ValueError("chunks must be a list.")

        doc_str = str(self.document_id)
        validated: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Chunk at index {idx} must be a dictionary, got {type(chunk).__name__}."
                )
            c_doc = chunk.get("document_id")
            if c_doc is None or str(c_doc).strip() == "":
                raise ValueError(
                    f"Chunk at index {idx} is missing document_id for document {self.document_id!r}."
                )
            if str(c_doc) != doc_str:
                raise ValueError(
                    f"Document isolation violation at chunk index {idx}: "
                    f"expected document_id {self.document_id!r}, got {c_doc!r}."
                )
            validated.append(dict(chunk))

        self.retrieved_chunks = validated
        self._set_status("chunks_retrieved")
        self.error = None
        self.touch()

    def set_generated_quiz(self, quiz: dict[str, Any]) -> None:
        if not isinstance(quiz, dict):
            raise ValueError("quiz must be a dictionary.")

        self.generated_quiz = dict(quiz)
        questions = quiz.get("questions")
        new_questions: list[dict[str, Any]] = []
        if isinstance(questions, list):
            for q in questions:
                if isinstance(q, dict):
                    new_questions.append(dict(q))
        self.asked_questions = new_questions
        self._set_status("quiz_generated")
        self.error = None
        self.touch()

    def set_validation_report(self, report: dict[str, Any]) -> None:
        if not isinstance(report, dict):
            raise ValueError("report must be a dictionary.")

        self.validation_report = dict(report)
        self._set_status("quiz_validated")
        self.error = None
        self.touch()

    def record_evaluation(
        self,
        submissions: list[dict[str, Any]],
        evaluation_result: dict[str, Any],
    ) -> None:
        if not isinstance(submissions, list):
            raise ValueError("submissions must be a list.")
        if not isinstance(evaluation_result, dict):
            raise ValueError("evaluation_result must be a dictionary.")

        self.submissions = [dict(s) for s in submissions if isinstance(s, dict)]
        self.evaluation_result = dict(evaluation_result)
        self._set_status("evaluated")
        self.error = None
        self.touch()

    def mark_failed(self, message: str) -> None:
        self._set_status("failed")
        self.error = str(message).strip() or "Unknown workflow error."
        self.touch()

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "session_id": self.session_id,
            "status": self.status,
            "topics": list(self.topics),
            "selected_topic": dict(self.selected_topic) if self.selected_topic else None,
            "preferences": self.preferences.to_dict(),
            "retrieved_chunks": list(self.retrieved_chunks),
            "generated_quiz": dict(self.generated_quiz) if self.generated_quiz else None,
            "validation_report": (
                dict(self.validation_report) if self.validation_report else None
            ),
            "asked_questions": list(self.asked_questions),
            "submissions": list(self.submissions),
            "evaluation_result": (
                dict(self.evaluation_result) if self.evaluation_result else None
            ),
            "error": self.error,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuizWorkflowState":
        if not isinstance(data, dict):
            raise ValueError("State payload must be a dictionary.")

        raw_prefs = data.get("preferences")
        preferences = (
            QuizPreferences()
            if raw_prefs is None
            else QuizPreferences.from_dict(raw_prefs)
        )

        status = _validate_status(data.get("status", "initialized"))

        return cls(
            document_id=data.get("document_id"),
            session_id=data.get("session_id"),
            status=status,
            topics=list(data.get("topics") or []),
            selected_topic=(
                dict(data["selected_topic"])
                if isinstance(data.get("selected_topic"), dict)
                else None
            ),
            preferences=preferences,
            retrieved_chunks=list(data.get("retrieved_chunks") or []),
            generated_quiz=(
                dict(data["generated_quiz"])
                if isinstance(data.get("generated_quiz"), dict)
                else None
            ),
            validation_report=(
                dict(data["validation_report"])
                if isinstance(data.get("validation_report"), dict)
                else None
            ),
            asked_questions=list(data.get("asked_questions") or []),
            submissions=list(data.get("submissions") or []),
            evaluation_result=(
                dict(data["evaluation_result"])
                if isinstance(data.get("evaluation_result"), dict)
                else None
            ),
            error=data.get("error"),
            updated_at=str(
                data.get("updated_at") or datetime.now(timezone.utc).isoformat()
            ),
        )
    def apply_validation_result(
        self,
        quiz: dict[str, Any],
        report: dict[str, Any],
    ) -> None:
        if not isinstance(quiz, dict):
            raise ValueError("quiz must be a dictionary.")
        if not isinstance(report, dict):
            raise ValueError("report must be a dictionary.")

        questions = quiz.get("questions")
        if not isinstance(questions, list) or not questions:
            raise ValueError("Validated quiz must contain at least one question.")

        self.generated_quiz = dict(quiz)
        self.asked_questions = [dict(q) for q in questions if isinstance(q, dict)]
        self.validation_report = dict(report)
        self._set_status("quiz_validated")
        self.error = None
        self.touch()