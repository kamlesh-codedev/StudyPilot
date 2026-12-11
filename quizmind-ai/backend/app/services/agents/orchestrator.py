from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from agents.state import QuizWorkflowState
from agents.tools import ControlledRetrievalTool
from agents.workflows import (
    QuizWorkflowDefinition,
    WorkflowDefinitionError,
    WorkflowPreconditionError,
    WorkflowStep,
    resolve_workflow,
)
from quiz_service.quiz_evaluator import QuizEvaluator
from quiz_service.quiz_generator import QuizGenerator
from quiz_service.topic_analyzer import TopicAnalyzer


class OrchestratorExecutionError(Exception):
    """Raised when a workflow step or orchestration precondition fails."""


@dataclass
class OrchestratorStepRecord:
    """Execution summary for a single workflow step."""

    step_id: str
    operation: str
    status: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "operation": self.operation,
            "status": self.status,
            "detail": self.detail,
        }


class QuizOrchestrator:
    """Coordinates workflow execution across state, tools, and quiz services."""

    def __init__(
        self,
        *,
        topic_analyzer: TopicAnalyzer | None = None,
        retrieval_tool: ControlledRetrievalTool | None = None,
        quiz_generator: QuizGenerator | None = None,
        quiz_evaluator: QuizEvaluator | None = None,
    ) -> None:
        self.topic_analyzer = topic_analyzer
        self.retrieval_tool = retrieval_tool
        self.quiz_generator = quiz_generator
        self.quiz_evaluator = quiz_evaluator

    def execute(
        self,
        workflow: QuizWorkflowDefinition | str,
        state: QuizWorkflowState,
        *,
        document_id: int | str | None = None,
        document_chunks: Iterable[Any] | None = None,
        selected_topic: str | dict[str, Any] | None = None,
        submissions: Sequence[dict[str, Any]] | None = None,
        num_questions: int | None = None,
        question_types: Sequence[str] | None = None,
        top_k: int | None = None,
        include_evaluation: bool = False,
        filter_invalid_questions: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(state, QuizWorkflowState):
            raise OrchestratorExecutionError(
                f"Expected QuizWorkflowState instance, got {type(state).__name__}."
            )

        try:
            wf_def = (
                resolve_workflow(
                    workflow,
                    include_evaluation=include_evaluation,
                    filter_invalid_questions=filter_invalid_questions,
                )
                if isinstance(workflow, str)
                else workflow
            )
            if not isinstance(wf_def, QuizWorkflowDefinition):
                raise WorkflowDefinitionError(
                    f"Invalid workflow definition: {type(wf_def).__name__}."
                )

            wf_def.validate_state_preconditions(state)
        except (WorkflowDefinitionError, WorkflowPreconditionError) as exc:
            state.mark_failed(str(exc))
            raise OrchestratorExecutionError(str(exc)) from exc

        step_records: list[OrchestratorStepRecord] = []

        for step in wf_def.steps:
            try:
                detail = self._run_step(
                    step=step,
                    state=state,
                    document_id=document_id,
                    document_chunks=document_chunks,
                    selected_topic=selected_topic,
                    submissions=submissions,
                    num_questions=num_questions,
                    question_types=question_types,
                    top_k=top_k,
                )
                step_records.append(
                    OrchestratorStepRecord(
                        step_id=step.step_id,
                        operation=step.operation,
                        status="completed",
                        detail=detail,
                    )
                )
            except Exception as exc:
                msg = f"Step {step.step_id!r} ({step.operation}) failed: {exc}"
                state.mark_failed(msg)
                raise OrchestratorExecutionError(msg) from exc

        return {
            "workflow": wf_def.name,
            "status": state.status,
            "steps": [r.to_dict() for r in step_records],
            "state": state.to_dict(),
        }

    def _run_step(
        self,
        *,
        step: WorkflowStep,
        state: QuizWorkflowState,
        document_id: int | str | None,
        document_chunks: Iterable[Any] | None,
        selected_topic: str | dict[str, Any] | None,
        submissions: Sequence[dict[str, Any]] | None,
        num_questions: int | None,
        question_types: Sequence[str] | None,
        top_k: int | None,
    ) -> str:
        op = step.operation

        if op == "set_document":
            target_doc = document_id if document_id is not None else state.document_id
            if target_doc is None or isinstance(target_doc, bool) or str(target_doc).strip() == "":
                raise OrchestratorExecutionError(
                    "document_id must be provided via argument or state before set_document."
                )
            state.set_document(target_doc)
            return f"document_id={state.document_id}"

        if op == "analyze_topics":
            if self.topic_analyzer is None:
                raise OrchestratorExecutionError("TopicAnalyzer is not configured.")
            if state.document_id is None:
                raise OrchestratorExecutionError("state.document_id is required for analyze_topics.")
            if document_chunks is None:
                raise OrchestratorExecutionError(
                    "document_chunks must be supplied for analyze_topics."
                )
            analysis = self.topic_analyzer.analyze(
                document_id=state.document_id,
                chunks=document_chunks,
            )
            topics = analysis.get("topics") if isinstance(analysis, dict) else None
            if not isinstance(topics, list):
                raise OrchestratorExecutionError(
                    "TopicAnalyzer returned invalid topics payload."
                )
            state.set_topics(topics)
            return f"topics_count={len(state.topics)}"

        if op == "select_topic":
            topic_input = selected_topic if selected_topic is not None else state.selected_topic
            if topic_input is None:
                raise OrchestratorExecutionError(
                    "selected_topic must be provided via argument or state."
                )
            chosen = state.select_topic(topic_input)
            return f"selected_topic={chosen.get('topic_name')}"

        if op == "retrieve_chunks":
            if self.retrieval_tool is None:
                raise OrchestratorExecutionError("ControlledRetrievalTool is not configured.")
            if state.document_id is None:
                raise OrchestratorExecutionError("state.document_id is required for retrieve_chunks.")
            if not isinstance(state.selected_topic, dict):
                raise OrchestratorExecutionError(
                    "state.selected_topic must be set before retrieve_chunks."
                )

            effective_k = top_k if top_k is not None else state.preferences.top_k
            section_titles = state.selected_topic.get("section_titles")
            tool_out = self.retrieval_tool.run(
                document_id=state.document_id,
                selected_topic=state.selected_topic,
                section_titles=section_titles if isinstance(section_titles, list) else None,
                top_k=effective_k,
            )
            chunks = tool_out.get("chunks") if isinstance(tool_out, dict) else None
            if not isinstance(chunks, list):
                raise OrchestratorExecutionError(
                    "ControlledRetrievalTool returned invalid chunks payload."
                )
            state.set_retrieved_chunks(chunks)
            return f"retrieved_chunks={len(state.retrieved_chunks)}"

        if op == "generate_quiz":
            if self.quiz_generator is None:
                raise OrchestratorExecutionError("QuizGenerator is not configured.")
            if state.document_id is None:
                raise OrchestratorExecutionError("state.document_id is required for generate_quiz.")
            if not isinstance(state.selected_topic, dict):
                raise OrchestratorExecutionError(
                    "state.selected_topic is required for generate_quiz."
                )
            if not state.retrieved_chunks:
                raise OrchestratorExecutionError(
                    "state.retrieved_chunks must be non-empty before generate_quiz."
                )

            target_q_count = (
                num_questions if num_questions is not None else state.preferences.num_questions
            )
            target_q_types = (
                list(question_types)
                if question_types is not None
                else list(state.preferences.question_types)
            )
            quiz = self.quiz_generator.generate(
                document_id=state.document_id,
                topic=state.selected_topic,
                chunks=state.retrieved_chunks,
                num_questions=target_q_count,
                question_types=target_q_types,
                existing_questions=state.asked_questions,
            )
            state.set_generated_quiz(quiz)
            questions = quiz.get("questions") if isinstance(quiz, dict) else []
            return f"generated_questions={len(questions) if isinstance(questions, list) else 0}"

        if op == "validate_quiz":
            if self.quiz_evaluator is None:
                raise OrchestratorExecutionError("QuizEvaluator is not configured.")
            if state.document_id is None:
                raise OrchestratorExecutionError("state.document_id is required for validate_quiz.")
            if not isinstance(state.generated_quiz, dict):
                raise OrchestratorExecutionError(
                    "state.generated_quiz must exist before validate_quiz."
                )
            if not state.retrieved_chunks:
                raise OrchestratorExecutionError(
                    "state.retrieved_chunks is required to validate quiz grounding."
                )

            raw_questions = state.generated_quiz.get("questions")
            questions = raw_questions if isinstance(raw_questions, list) else []

            report = self.quiz_evaluator.validate_quiz(
                document_id=state.document_id,
                questions=questions,
                evidence_chunks=state.retrieved_chunks,
            )
            if not isinstance(report, dict):
                raise OrchestratorExecutionError(
                    "QuizEvaluator.validate_quiz() returned an invalid non-dict report."
                )

            should_filter = bool(step.params.get("filter_invalid", True))
            if should_filter:
                raw_results = report.get("results")
                if not isinstance(raw_results, list):
                    raise OrchestratorExecutionError(
                        "Validation report missing 'results' list required for filtering."
                    )
                valid_qids = {
                    str(item.get("question_id"))
                    for item in raw_results
                    if isinstance(item, dict) and item.get("is_valid") is True
                }
                filtered_questions = [
                    q
                    for q in questions
                    if isinstance(q, dict) and str(q.get("question_id")) in valid_qids
                ]
                if not filtered_questions:
                    raise OrchestratorExecutionError(
                        "All generated questions failed source-evidence validation; "
                        "no valid questions remain."
                    )
                updated_quiz = dict(state.generated_quiz)
                updated_quiz["questions"] = filtered_questions
                updated_quiz["question_count"] = len(filtered_questions)
                state.apply_validation_result(updated_quiz, report)
            else:
                if not questions:
                    raise OrchestratorExecutionError(
                        "Cannot validate quiz with zero generated questions."
                    )
                state.apply_validation_result(state.generated_quiz, report)

            valid_cnt = report.get("valid_count", 0)
            total_cnt = report.get("total_questions", len(questions))
            return f"valid_questions={valid_cnt}/{total_cnt}"

        if op == "evaluate_submission":
            if self.quiz_evaluator is None:
                raise OrchestratorExecutionError("QuizEvaluator is not configured.")
            if state.document_id is None:
                raise OrchestratorExecutionError(
                    "state.document_id is required for evaluate_submission."
                )
            if not isinstance(state.generated_quiz, dict):
                raise OrchestratorExecutionError(
                    "state.generated_quiz must exist before evaluate_submission."
                )
            if submissions is None:
                raise OrchestratorExecutionError(
                    "submissions must be provided for evaluate_submission."
                )

            questions = state.generated_quiz.get("questions")
            q_list = questions if isinstance(questions, list) else []
            sub_list = [dict(s) for s in submissions if isinstance(s, dict)]

            eval_res = self.quiz_evaluator.evaluate_submission(
                document_id=state.document_id,
                questions=q_list,
                submissions=sub_list,
                evidence_chunks=state.retrieved_chunks or None,
            )
            if not isinstance(eval_res, dict):
                raise OrchestratorExecutionError(
                    "QuizEvaluator.evaluate_submission() returned an invalid non-dict result."
                )

            state.record_evaluation(submissions=sub_list, evaluation_result=eval_res)
            pct = eval_res.get("percentage", 0.0)
            return f"score={pct}%"

        raise OrchestratorExecutionError(f"Unsupported step operation: {op!r}.")