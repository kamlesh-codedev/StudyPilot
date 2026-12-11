from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Callable, Iterable, Sequence


LLMJsonCaller = Callable[[str, str], dict[str, Any] | str]

SUPPORTED_QUESTION_TYPES = ("mcq", "true_false", "short_answer")


class QuizEvaluationError(Exception):
    """Base error raised when quiz validation or student answer evaluation fails."""


class InvalidEvaluatorResponseError(QuizEvaluationError):
    """Raised when an LLM grading or grounding check returns malformed or invalid JSON."""


@dataclass(frozen=True)
class QuizEvaluatorConfig:
    """Configuration for source-evidence quiz validation and answer grading."""

    pass_threshold: float = 0.6
    short_answer_jaccard_threshold: float = 0.8
    min_short_answer_tokens: int = 2
    require_source_chunks: bool = True
    strict_evidence_check: bool = False

    def __post_init__(self) -> None:
        for field_name, val in (
            ("pass_threshold", self.pass_threshold),
            ("short_answer_jaccard_threshold", self.short_answer_jaccard_threshold),
        ):
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError(f"{field_name} must be a number, got {val!r}.")
            if math.isnan(val) or not (0.0 <= val <= 1.0):
                raise ValueError(
                    f"{field_name} must be between 0.0 and 1.0, got {val!r}."
                )

        if (
            not isinstance(self.min_short_answer_tokens, int)
            or isinstance(self.min_short_answer_tokens, bool)
            or self.min_short_answer_tokens <= 0
        ):
            raise ValueError(
                "min_short_answer_tokens must be a positive integer, got "
                f"{self.min_short_answer_tokens!r}."
            )


@dataclass
class EvidenceChunk:
    """Source chunk used to validate quiz grounding or grade short answers."""

    chunk_index: int
    content: str
    section_title: str | None = None
    document_id: int | str | None = None

    @classmethod
    def from_raw(cls, raw: "EvidenceChunk | dict[str, Any]") -> "EvidenceChunk":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise QuizEvaluationError(f"Invalid chunk item type: {type(raw).__name__}.")

        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        raw_idx = raw.get("chunk_index", meta.get("chunk_index"))
        if raw_idx is None or isinstance(raw_idx, bool):
            raise QuizEvaluationError("Evidence chunk is missing a valid integer chunk_index.")
        try:
            idx_val = int(raw_idx)
        except (TypeError, ValueError) as exc:
            raise QuizEvaluationError(
                f"Invalid chunk_index in evidence chunk: {raw_idx!r}."
            ) from exc

        doc_id = raw.get("document_id", meta.get("document_id"))
        section = raw.get("section_title") or raw.get("section") or meta.get("section_title")
        content = str(raw.get("content") or raw.get("text") or "").strip()

        return cls(
            chunk_index=idx_val,
            content=content,
            section_title=str(section).strip() if section else None,
            document_id=doc_id,
        )


@dataclass
class QuestionValidationResult:
    """Validation outcome for a single generated quiz question."""

    question_id: str
    is_valid: bool
    issues: list[str] = field(default_factory=list)
    grounded_chunk_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "is_valid": self.is_valid,
            "issues": self.issues,
            "grounded_chunk_indices": self.grounded_chunk_indices,
        }


@dataclass
class AnswerEvaluationResult:
    """Grading result for a single student answer."""

    question_id: str
    is_correct: bool
    score: float
    max_score: float
    student_answer: str
    correct_answer: str
    feedback: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "is_correct": self.is_correct,
            "score": self.score,
            "max_score": self.max_score,
            "student_answer": self.student_answer,
            "correct_answer": self.correct_answer,
            "feedback": self.feedback,
        }


class QuizEvaluator:
    """Separates quiz question validation against source chunks from student answer grading."""

    def __init__(
        self,
        config: QuizEvaluatorConfig | None = None,
        llm_caller: LLMJsonCaller | None = None,
    ) -> None:
        self._config = config or QuizEvaluatorConfig()
        self._llm_caller = llm_caller

    # ------------------------------------------------------------------
    # Responsibility 1: Generated Quiz Validation Against Source Evidence
    # ------------------------------------------------------------------

    def validate_quiz(
        self,
        document_id: int | str,
        questions: Sequence[dict[str, Any]],
        evidence_chunks: Iterable[EvidenceChunk | dict[str, Any]],
    ) -> dict[str, Any]:
        if document_id is None or str(document_id).strip() == "":
            raise QuizEvaluationError("document_id is required for quiz validation.")

        chunks_by_index = self._index_evidence_chunks(
            document_id=document_id,
            evidence_chunks=evidence_chunks,
        )
        if self._config.require_source_chunks and not chunks_by_index:
            raise QuizEvaluationError(
                f"No valid evidence chunks provided for document {document_id!r}."
            )

        results: list[QuestionValidationResult] = []
        for idx, q in enumerate(questions):
            qid = str(q.get("question_id") or f"Q{idx + 1}").strip()
            res = self._validate_single_question(
                question_id=qid,
                question_data=q,
                chunks_by_index=chunks_by_index,
            )
            results.append(res)

        valid_count = sum(1 for r in results if r.is_valid)
        return {
            "document_id": document_id,
            "total_questions": len(results),
            "valid_count": valid_count,
            "invalid_count": len(results) - valid_count,
            "all_valid": len(results) > 0 and valid_count == len(results),
            "results": [r.to_dict() for r in results],
        }

    def _validate_single_question(
        self,
        question_id: str,
        question_data: dict[str, Any],
        chunks_by_index: dict[int, EvidenceChunk],
    ) -> QuestionValidationResult:
        issues: list[str] = []

        if not isinstance(question_data, dict):
            return QuestionValidationResult(
                question_id=question_id,
                is_valid=False,
                issues=["Question entry must be a dictionary."],
                grounded_chunk_indices=[],
            )

        q_type = (
            str(question_data.get("question_type") or question_data.get("type") or "")
            .strip()
            .lower()
        )
        prompt = str(
            question_data.get("question") or question_data.get("prompt") or ""
        ).strip()
        correct_answer = str(
            question_data.get("correct_answer") or question_data.get("answer") or ""
        ).strip()
        explanation = str(question_data.get("explanation") or "").strip()

        if q_type not in SUPPORTED_QUESTION_TYPES:
            issues.append(f"Unsupported question_type: {q_type!r}.")
        if not prompt:
            issues.append("Question text is empty.")
        if not correct_answer:
            issues.append("Correct answer is empty.")
        if not explanation:
            issues.append("Explanation is missing or empty.")

        raw_options = question_data.get("options")
        options_list = (
            [str(o).strip() for o in raw_options if str(o).strip()]
            if isinstance(raw_options, list)
            else []
        )

        if q_type == "mcq":
            unique_lower = {o.lower() for o in options_list}
            if len(options_list) != 4 or len(unique_lower) != 4:
                issues.append("MCQ must contain exactly 4 distinct non-empty options.")
            elif not any(o.lower() == correct_answer.lower() for o in options_list):
                issues.append("MCQ correct_answer must match one of the 4 options.")
        elif q_type == "true_false":
            if correct_answer.capitalize() not in ("True", "False"):
                issues.append("True/False correct_answer must be 'True' or 'False'.")
            if options_list and [o.capitalize() for o in options_list] != ["True", "False"]:
                issues.append("True/False options must be ['True', 'False'] when provided.")
        elif q_type == "short_answer":
            if options_list:
                issues.append("Short answer questions must not include options.")

        raw_sources = (
            question_data.get("source_chunk_indices")
            or question_data.get("chunk_indices")
            or []
        )
        grounded_indices: list[int] = []
        if not isinstance(raw_sources, list) or not raw_sources:
            issues.append("Missing source_chunk_indices evidence references.")
        else:
            seen_idx: set[int] = set()
            for raw_idx in raw_sources:
                if isinstance(raw_idx, bool):
                    issues.append(f"Invalid boolean chunk index: {raw_idx!r}.")
                    continue
                try:
                    idx_int = int(raw_idx)
                except (TypeError, ValueError):
                    issues.append(f"Non-integer chunk index: {raw_idx!r}.")
                    continue

                if idx_int not in chunks_by_index:
                    issues.append(
                        f"Chunk index {idx_int} is not present in supplied document evidence."
                    )
                elif idx_int not in seen_idx:
                    seen_idx.add(idx_int)
                    grounded_indices.append(idx_int)

        grounded_indices.sort()

        if grounded_indices and (
            self._config.strict_evidence_check or self._llm_caller is not None
        ):
            cited_texts = [
                {
                    "chunk_index": i,
                    "section_title": chunks_by_index[i].section_title,
                    "content": chunks_by_index[i].content,
                }
                for i in grounded_indices
            ]
            evidence_issues = self._check_evidence_grounding(
                question=prompt,
                question_type=q_type,
                options=options_list,
                correct_answer=correct_answer,
                explanation=explanation,
                cited_chunks=cited_texts,
            )
            issues.extend(evidence_issues)

        return QuestionValidationResult(
            question_id=question_id,
            is_valid=len(issues) == 0,
            issues=issues,
            grounded_chunk_indices=grounded_indices,
        )

    def _check_evidence_grounding(
        self,
        question: str,
        question_type: str,
        options: list[str],
        correct_answer: str,
        explanation: str,
        cited_chunks: list[dict[str, Any]],
    ) -> list[str]:
        if self._llm_caller is None:
            return []

        system_prompt = (
            "You verify whether a quiz question, its correct answer, and its explanation "
            "are supported by the cited source chunks from a study document. "
            "Flag unsupported claims or answers contradicted by the chunks. "
            "Respond strictly as JSON: {\"is_grounded\": bool, \"issues\": [string]}."
        )
        user_prompt = (
            f"Question Type: {question_type}\n"
            f"Question: {question}\n"
            f"Options: {json.dumps(options, ensure_ascii=False)}\n"
            f"Correct Answer: {correct_answer}\n"
            f"Explanation: {explanation}\n"
            f"Cited Chunks: {json.dumps(cited_chunks, ensure_ascii=False)}"
        )
        parsed = self._invoke_json(system_prompt, user_prompt)
        is_grounded = parsed.get("is_grounded")
        if not isinstance(is_grounded, bool):
            raise InvalidEvaluatorResponseError(
                "Expected boolean 'is_grounded' in evidence grounding response, got "
                f"{is_grounded!r}."
            )

        raw_issues = parsed.get("issues", [])
        if not isinstance(raw_issues, list):
            raise InvalidEvaluatorResponseError(
                "Expected 'issues' list in evidence grounding response."
            )

        issues: list[str] = []
        for item in raw_issues:
            msg = str(item).strip()
            if msg:
                issues.append(msg)

        if not is_grounded and not issues:
            issues.append("Question or answer is not supported by cited source chunks.")

        return issues

    # ------------------------------------------------------------------
    # Responsibility 2: Student Answer Evaluation and Scoring
    # ------------------------------------------------------------------

    def evaluate_submission(
        self,
        document_id: int | str,
        questions: Sequence[dict[str, Any]],
        submissions: Sequence[dict[str, Any]],
        evidence_chunks: Iterable[EvidenceChunk | dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if document_id is None or str(document_id).strip() == "":
            raise QuizEvaluationError("document_id is required for answer evaluation.")

        chunks_by_index: dict[int, EvidenceChunk] = {}
        if evidence_chunks is not None:
            chunks_by_index = self._index_evidence_chunks(
                document_id=document_id,
                evidence_chunks=evidence_chunks,
            )

        answers_by_qid: dict[str, str] = {}
        for idx, sub in enumerate(submissions):
            if not isinstance(sub, dict):
                continue
            qid = str(
                sub.get("question_id") or sub.get("id") or f"Q{idx + 1}"
            ).strip()
            ans = str(
                sub.get("student_answer")
                or sub.get("answer")
                or sub.get("selected_answer")
                or ""
            ).strip()
            answers_by_qid[qid] = ans

        evaluations: list[AnswerEvaluationResult] = []
        total_earned = 0.0
        total_possible = 0.0

        for idx, q in enumerate(questions):
            if not isinstance(q, dict):
                continue
            qid = str(q.get("question_id") or f"Q{idx + 1}").strip()
            student_ans = answers_by_qid.get(qid, "")
            max_pts = self._resolve_question_points(q)
            total_possible += max_pts

            result = self._grade_single_answer(
                question_id=qid,
                question_data=q,
                student_answer=student_ans,
                max_score=max_pts,
                chunks_by_index=chunks_by_index,
            )
            total_earned += result.score
            evaluations.append(result)

        percentage = (
            round((total_earned / total_possible) * 100.0, 2)
            if total_possible > 0
            else 0.0
        )
        ratio = (total_earned / total_possible) if total_possible > 0 else 0.0
        correct_count = sum(1 for e in evaluations if e.is_correct)

        return {
            "document_id": document_id,
            "total_questions": len(evaluations),
            "correct_count": correct_count,
            "earned_points": round(total_earned, 2),
            "max_points": round(total_possible, 2),
            "percentage": percentage,
            "passed": ratio >= self._config.pass_threshold,
            "results": [e.to_dict() for e in evaluations],
        }

    def _grade_single_answer(
        self,
        question_id: str,
        question_data: dict[str, Any],
        student_answer: str,
        max_score: float,
        chunks_by_index: dict[int, EvidenceChunk],
    ) -> AnswerEvaluationResult:
        q_type = (
            str(question_data.get("question_type") or question_data.get("type") or "")
            .strip()
            .lower()
        )
        correct_answer = str(
            question_data.get("correct_answer") or question_data.get("answer") or ""
        ).strip()
        explanation = str(question_data.get("explanation") or "").strip()
        prompt = str(
            question_data.get("question") or question_data.get("prompt") or ""
        ).strip()

        if not student_answer:
            return AnswerEvaluationResult(
                question_id=question_id,
                is_correct=False,
                score=0.0,
                max_score=max_score,
                student_answer="",
                correct_answer=correct_answer,
                feedback=explanation or "No answer submitted.",
            )

        if q_type in ("mcq", "true_false"):
            is_match = self._normalize_text(student_answer) == self._normalize_text(
                correct_answer
            )
            score = max_score if is_match else 0.0
            feedback = (
                explanation
                if explanation
                else (
                    "Correct answer."
                    if is_match
                    else f"Expected '{correct_answer}'."
                )
            )
            return AnswerEvaluationResult(
                question_id=question_id,
                is_correct=is_match,
                score=score,
                max_score=max_score,
                student_answer=student_answer,
                correct_answer=correct_answer,
                feedback=feedback,
            )

        # Short answer grading: strict deterministic check first, then LLM rubric grader
        if self._is_token_match(student_answer, correct_answer):
            return AnswerEvaluationResult(
                question_id=question_id,
                is_correct=True,
                score=max_score,
                max_score=max_score,
                student_answer=student_answer,
                correct_answer=correct_answer,
                feedback=explanation or "Answer matches the expected response.",
            )

        if self._llm_caller is not None:
            chunk_texts = self._collect_cited_chunk_texts(question_data, chunks_by_index)
            graded = self._grade_short_answer_with_llm(
                question=prompt,
                correct_answer=correct_answer,
                student_answer=student_answer,
                explanation=explanation,
                evidence_texts=chunk_texts,
                max_score=max_score,
            )
            return AnswerEvaluationResult(
                question_id=question_id,
                is_correct=graded["is_correct"],
                score=graded["score"],
                max_score=max_score,
                student_answer=student_answer,
                correct_answer=correct_answer,
                feedback=graded["feedback"],
            )

        return AnswerEvaluationResult(
            question_id=question_id,
            is_correct=False,
            score=0.0,
            max_score=max_score,
            student_answer=student_answer,
            correct_answer=correct_answer,
            feedback=explanation or f"Expected '{correct_answer}'.",
        )

    def _grade_short_answer_with_llm(
        self,
        question: str,
        correct_answer: str,
        student_answer: str,
        explanation: str,
        evidence_texts: list[str],
        max_score: float,
    ) -> dict[str, Any]:
        assert self._llm_caller is not None
        system_prompt = (
            "You grade a student's short answer against the reference answer and study chunks. "
            "Award credit between 0.0 and 1.0 (ratio of max_score) fairly based on factual accuracy. "
            "Respond strictly as JSON: {\"score_ratio\": float, \"is_correct\": bool, \"feedback\": string}."
        )
        user_prompt = (
            f"Question: {question}\n"
            f"Reference Answer: {correct_answer}\n"
            f"Explanation: {explanation}\n"
            f"Student Answer: {student_answer}\n"
            f"Supporting Evidence: {json.dumps(evidence_texts, ensure_ascii=False)}"
        )
        parsed = self._invoke_json(system_prompt, user_prompt)

        raw_ratio = parsed.get("score_ratio")
        if raw_ratio is None or isinstance(raw_ratio, bool):
            raise InvalidEvaluatorResponseError(
                f"Expected numeric 'score_ratio' in grading response, got {raw_ratio!r}."
            )
        try:
            ratio = float(raw_ratio)
        except (TypeError, ValueError) as exc:
            raise InvalidEvaluatorResponseError(
                f"Invalid 'score_ratio' value in grading response: {raw_ratio!r}."
            ) from exc

        if math.isnan(ratio) or math.isinf(ratio) or not (0.0 <= ratio <= 1.0):
            raise InvalidEvaluatorResponseError(
                f"'score_ratio' must be between 0.0 and 1.0, got {ratio!r}."
            )

        raw_is_correct = parsed.get("is_correct")
        if raw_is_correct is not None and not isinstance(raw_is_correct, bool):
            raise InvalidEvaluatorResponseError(
                "Expected boolean 'is_correct' in grading response, got "
                f"{raw_is_correct!r}."
            )

        derived_correct = ratio >= 0.8
        is_correct = raw_is_correct if isinstance(raw_is_correct, bool) else derived_correct
        if is_correct != derived_correct:
            is_correct = derived_correct

        score = round(ratio * max_score, 2)
        feedback = str(parsed.get("feedback") or explanation or "").strip()
        return {
            "score": score,
            "is_correct": is_correct,
            "feedback": feedback,
        }

    # ------------------------------------------------------------------
    # Shared Helpers (Evidence Indexing, Text Normalization, JSON Parsing)
    # ------------------------------------------------------------------

    @staticmethod
    def _index_evidence_chunks(
        document_id: int | str,
        evidence_chunks: Iterable[EvidenceChunk | dict[str, Any]],
    ) -> dict[int, EvidenceChunk]:
        target_doc = str(document_id)
        indexed: dict[int, EvidenceChunk] = {}
        for raw in evidence_chunks:
            chunk = EvidenceChunk.from_raw(raw)
            if chunk.document_id is None or str(chunk.document_id) != target_doc:
                continue
            indexed[chunk.chunk_index] = chunk
        return indexed

    @staticmethod
    def _collect_cited_chunk_texts(
        question_data: dict[str, Any],
        chunks_by_index: dict[int, EvidenceChunk],
    ) -> list[str]:
        raw_sources = (
            question_data.get("source_chunk_indices")
            or question_data.get("chunk_indices")
            or []
        )
        texts: list[str] = []
        if isinstance(raw_sources, list):
            for val in raw_sources:
                if isinstance(val, bool):
                    continue
                try:
                    idx_val = int(val)
                except (TypeError, ValueError):
                    continue
                if idx_val in chunks_by_index and chunks_by_index[idx_val].content:
                    texts.append(chunks_by_index[idx_val].content)
        return texts

    @staticmethod
    def _resolve_question_points(question_data: dict[str, Any]) -> float:
        raw_pts = question_data.get("points", 1.0)
        if isinstance(raw_pts, bool):
            return 1.0
        try:
            pts = float(raw_pts)
        except (TypeError, ValueError):
            return 1.0
        if math.isnan(pts) or math.isinf(pts) or pts <= 0:
            return 1.0
        return pts

    def _is_token_match(self, student_answer: str, correct_answer: str) -> bool:
        norm_student = self._normalize_text(student_answer)
        norm_correct = self._normalize_text(correct_answer)
        if not norm_student or not norm_correct:
            return False
        if norm_student == norm_correct:
            return True

        s_tokens = set(norm_student.split())
        c_tokens = set(norm_correct.split())
        if (
            len(s_tokens) < self._config.min_short_answer_tokens
            or len(c_tokens) < self._config.min_short_answer_tokens
        ):
            return False

        union_size = len(s_tokens | c_tokens)
        if union_size == 0:
            return False

        jaccard = len(s_tokens & c_tokens) / union_size
        return jaccard >= self._config.short_answer_jaccard_threshold

    @staticmethod
    def _normalize_text(text: str) -> str:
        lowered = text.lower()
        cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
        return " ".join(cleaned.split())

    def _invoke_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        assert self._llm_caller is not None
        raw_response = self._llm_caller(system_prompt, user_prompt)
        if isinstance(raw_response, dict):
            return raw_response

        text = str(raw_response).strip()
        if not text:
            raise InvalidEvaluatorResponseError("LLM returned an empty response.")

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
            raise InvalidEvaluatorResponseError(
                f"Evaluator LLM response is not valid JSON: {exc.msg}"
            ) from exc

        if not isinstance(loaded, dict):
            raise InvalidEvaluatorResponseError(
                f"Expected top-level JSON object, got {type(loaded).__name__}."
            )

        return loaded