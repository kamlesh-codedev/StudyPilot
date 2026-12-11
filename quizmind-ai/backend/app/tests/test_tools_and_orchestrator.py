from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import pytest

from agents.orchestrator import OrchestratorExecutionError, QuizOrchestrator
from agents.state import QuizPreferences, QuizWorkflowState
from agents.tools import ControlledRetrievalTool
from agents.workflows import build_quiz_evaluation_workflow, build_quiz_generation_workflow
from quiz_service.quiz_evaluator import QuizEvaluator
from quiz_service.quiz_generator import QuizGenerator
from quiz_service.topic_analyzer import TopicAnalyzer


@dataclass
class FakeSearchHit:
    document_id: int | str
    chunk_index: int
    section_title: str | None
    content: str
    score: float = 0.9

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "chunk_index": self.chunk_index,
            "section_title": self.section_title,
            "content": self.content,
            "score": self.score,
        }


class FakeRetriever:
    def __init__(self, hits_by_call: list[list[Any]]) -> None:
        self._hits_by_call = list(hits_by_call)
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        document_id: int | str | None = None,
        section_title: str | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "document_id": document_id,
                "section_title": section_title,
            }
        )
        if self._hits_by_call:
            return self._hits_by_call.pop(0)
        return []


# ---------------------------------------------------------------------------
# ControlledRetrievalTool Tests
# ---------------------------------------------------------------------------


def test_retrieval_tool_invalid_top_k_config() -> None:
    retriever = FakeRetriever([])
    with pytest.raises(ValueError):
        ControlledRetrievalTool(retriever=retriever, default_top_k=0)
    with pytest.raises(ValueError):
        ControlledRetrievalTool(retriever=retriever, max_top_k=-1)
    with pytest.raises(ValueError):
        ControlledRetrievalTool(retriever=retriever, default_top_k=8, max_top_k=5)
    with pytest.raises(ValueError):
        ControlledRetrievalTool(retriever=retriever, default_top_k=True)  # type: ignore[arg-type]


def test_retrieval_tool_per_section_dedup_and_doc_isolation() -> None:
    retriever = FakeRetriever(
        hits_by_call=[
            # Call 1: section_title="Normalization"
            [
                FakeSearchHit(12, 2, "Normalization", "1NF removes repeating groups.", 0.85),
                FakeSearchHit(99, 1, "Normalization", "Leaked chunk from doc 99.", 0.99),
            ],
            # Call 2: section_title="Normal Forms" (includes duplicate chunk 2 + new chunk 3)
            [
                FakeSearchHit(12, 2, "Normalization", "1NF removes repeating groups.", 0.85),
                FakeSearchHit(12, 3, "Normal Forms", "3NF eliminates transitive dependencies.", 0.92),
                FakeSearchHit(12, 4, "Other Section", "General notes chunk.", 0.70),
            ],
        ]
    )
    tool = ControlledRetrievalTool(retriever=retriever, default_top_k=3, max_top_k=10)

    out = tool.run(
        document_id=12,
        selected_topic={
            "topic_name": "Database Normalization",
            "description": "1NF, 2NF, 3NF and functional dependencies.",
            "section_titles": ["Normalization", "Normal Forms"],
        },
        top_k=2,
    )

    assert len(retriever.calls) == 2
    assert retriever.calls[0]["section_title"] == "Normalization"
    assert retriever.calls[1]["section_title"] == "Normal Forms"
    assert retriever.calls[0]["document_id"] == 12

    assert out["document_id"] == 12
    assert len(out["chunks"]) == 2
    assert all(c["document_id"] == 12 for c in out["chunks"])
    assert out["chunks"][0]["chunk_index"] == 3  # higher score (0.92) in preferred section


def test_retrieval_tool_fallback_when_section_hits_filtered_out() -> None:
    retriever = FakeRetriever(
        hits_by_call=[
            # Section-specific call returns only another document's chunk
            [FakeSearchHit(99, 0, "Normalization", "Wrong document hit.", 0.95)],
            # Fallback call with section_title=None returns target document chunk
            [FakeSearchHit(12, 5, "Overview", "Valid chunk from doc 12.", 0.88)],
        ]
    )
    tool = ControlledRetrievalTool(retriever=retriever)

    out = tool.run(
        document_id=12,
        selected_topic={"topic_name": "Normalization", "section_titles": ["Normalization"]},
    )

    assert len(retriever.calls) == 2
    assert retriever.calls[1]["section_title"] is None
    assert len(out["chunks"]) == 1
    assert out["chunks"][0]["chunk_index"] == 5


# ---------------------------------------------------------------------------
# QuizOrchestrator Integration Tests
# ---------------------------------------------------------------------------


def _build_orchestrator_for_integration() -> QuizOrchestrator:
    def fake_llm(system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if "Identify distinct, important study topics" in system_prompt:
            return {
                "topics": [
                    {
                        "topic_id": "T1",
                        "topic_name": "Database Normalization",
                        "description": "Normal forms and dependency reduction.",
                        "section_titles": ["Normalization"],
                        "chunk_indices": [0, 1],
                        "importance": 0.95,
                    }
                ]
            }
        if "Create questions strictly grounded" in system_prompt:
            return {
                "questions": [
                    {
                        "question_type": "mcq",
                        "question": "Which normal form removes transitive dependencies?",
                        "options": ["1NF", "2NF", "3NF", "BCNF"],
                        "correct_answer": "3NF",
                        "explanation": "Chunk 1 explains 3NF transitive dependency removal.",
                        "source_chunk_indices": [1],
                    },
                    {
                        "question_type": "true_false",
                        "question": "1NF eliminates repeating groups.",
                        "options": ["True", "False"],
                        "correct_answer": "True",
                        "explanation": "Chunk 0 states 1NF removes repeating groups.",
                        "source_chunk_indices": [0],
                    },
                ]
            }
        raise AssertionError(f"Unexpected prompt in test: {system_prompt}")

    retriever = FakeRetriever(
        hits_by_call=[
            [
                FakeSearchHit(12, 0, "Normalization", "1NF eliminates repeating groups.", 0.9),
                FakeSearchHit(12, 1, "Normalization", "3NF removes transitive dependencies.", 0.95),
            ]
        ]
    )

    return QuizOrchestrator(
        topic_analyzer=TopicAnalyzer(llm_caller=fake_llm),
        retrieval_tool=ControlledRetrievalTool(retriever=retriever, default_top_k=5),
        quiz_generator=QuizGenerator(llm_caller=fake_llm),
        quiz_evaluator=QuizEvaluator(),
    )


def test_orchestrator_full_quiz_session_and_evaluation() -> None:
    orchestrator = _build_orchestrator_for_integration()
    state = QuizWorkflowState(
        session_id="sess-test-1",
        preferences=QuizPreferences(num_questions=2, question_types=["mcq", "true_false"]),
    )
    doc_chunks = [
        {"document_id": 12, "chunk_index": 0, "section_title": "Normalization", "content": "1NF eliminates repeating groups."},
        {"document_id": 12, "chunk_index": 1, "section_title": "Normalization", "content": "3NF removes transitive dependencies."},
    ]

    result = orchestrator.execute(
        "full_quiz_session",
        state,
        document_id=12,
        document_chunks=doc_chunks,
        selected_topic="Database Normalization",
        num_questions=2,
    )

    assert result["status"] == "quiz_validated"
    assert state.generated_quiz is not None
    assert state.generated_quiz["question_count"] == 2
    assert len(state.retrieved_chunks) == 2

    eval_out = orchestrator.execute(
        build_quiz_evaluation_workflow(),
        state,
        submissions=[
            {"question_id": "Q1", "student_answer": "3NF"},
            {"question_id": "Q2", "student_answer": "True"},
        ],
    )

    assert eval_out["status"] == "evaluated"
    assert state.evaluation_result is not None
    assert state.evaluation_result["percentage"] == 100.0
    assert state.evaluation_result["passed"] is True


def test_orchestrator_fails_when_all_questions_invalid_with_filter() -> None:
    def bad_question_llm(system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "questions": [
                {
                    "question_type": "mcq",
                    "question": "Ungrounded or bad MCQ",
                    "options": ["A", "B", "C", "D"],
                    "correct_answer": "A",
                    "explanation": "Explains A",
                    "source_chunk_indices": [999],  # not in retrieved chunks
                }
            ]
        }

    retriever = FakeRetriever(
        hits_by_call=[[FakeSearchHit(12, 0, "Intro", "Only chunk 0 exists.", 0.8)]]
    )
    orchestrator = QuizOrchestrator(
        retrieval_tool=ControlledRetrievalTool(retriever=retriever),
        quiz_generator=QuizGenerator(llm_caller=bad_question_llm),
        quiz_evaluator=QuizEvaluator(),
    )
    state = QuizWorkflowState()
    state.set_document(12)
    state.select_topic({"topic_name": "Intro", "section_titles": ["Intro"]})

    gen_wf = build_quiz_generation_workflow(
        include_topic_selection=False,
        filter_invalid_questions=True,
    )

    with pytest.raises(OrchestratorExecutionError):
        orchestrator.execute(gen_wf, state, document_id=12)

    assert state.status == "failed"
    assert state.error is not None