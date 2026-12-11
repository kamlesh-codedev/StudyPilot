from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


WORKFLOW_STEP_NAMES = (
    "set_document",
    "analyze_topics",
    "select_topic",
    "retrieve_chunks",
    "generate_quiz",
    "validate_quiz",
    "evaluate_submission",
)

# Operations that must be satisfied before a dependent step executes.
STEP_PREREQUISITES: dict[str, tuple[str, ...]] = {
    "analyze_topics": ("set_document",),
    "select_topic": ("set_document",),
    "retrieve_chunks": ("set_document", "select_topic"),
    "generate_quiz": ("retrieve_chunks",),
    "validate_quiz": ("generate_quiz",),
    "evaluate_submission": ("validate_quiz",),
}

# Maps external state prerequisites to the workflow prerequisite operation
# they satisfy when that operation is absent from the workflow steps.
EXTERNAL_PREREQUISITE_TO_OPERATION: dict[str, str] = {
    "document_id": "set_document",
    "selected_topic": "select_topic",
    "retrieved_chunks": "retrieve_chunks",
    "generated_quiz": "generate_quiz",
    "validated_quiz": "validate_quiz",
}

KNOWN_EXTERNAL_PREREQUISITES = tuple(EXTERNAL_PREREQUISITE_TO_OPERATION.keys())


class WorkflowDefinitionError(Exception):
    """Raised when a workflow definition or step sequence is invalid."""


class WorkflowPreconditionError(Exception):
    """Raised when workflow state does not satisfy declared external prerequisites."""


@dataclass(frozen=True)
class WorkflowStep:
    """Single ordered step inside a quiz workflow definition."""

    step_id: str
    operation: str
    description: str = ""
    required: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise WorkflowDefinitionError("step_id must be a non-empty string.")

        if not isinstance(self.operation, str) or self.operation not in WORKFLOW_STEP_NAMES:
            raise WorkflowDefinitionError(
                f"Unsupported workflow operation {self.operation!r}. "
                f"Allowed operations: {WORKFLOW_STEP_NAMES}."
            )

        if not isinstance(self.description, str):
            raise WorkflowDefinitionError(
                f"description must be a string, got {type(self.description).__name__}."
            )

        if not isinstance(self.required, bool):
            raise WorkflowDefinitionError(
                f"required must be a boolean, got {type(self.required).__name__}."
            )

        if not isinstance(self.params, dict):
            raise WorkflowDefinitionError(
                f"params must be a dictionary, got {type(self.params).__name__}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "operation": self.operation,
            "description": self.description,
            "required": self.required,
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class QuizWorkflowDefinition:
    """Ordered sequence of steps defining a workflow execution plan."""

    name: str
    steps: tuple[WorkflowStep, ...]
    description: str = ""
    external_prerequisites: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise WorkflowDefinitionError("Workflow name must be a non-empty string.")
        if not isinstance(self.description, str):
            raise WorkflowDefinitionError(
                f"description must be a string, got {type(self.description).__name__}."
            )
        if not isinstance(self.external_prerequisites, tuple):
            raise WorkflowDefinitionError(
                "external_prerequisites must be a tuple of prerequisite names."
            )
        if not self.steps:
            raise WorkflowDefinitionError(
                f"Workflow {self.name!r} must define at least one step."
            )

        seen_ids: set[str] = set()
        workflow_operations: set[str] = set()
        for step in self.steps:
            if not isinstance(step, WorkflowStep):
                raise WorkflowDefinitionError(
                    f"Expected WorkflowStep instance, got {type(step).__name__}."
                )
            if step.step_id in seen_ids:
                raise WorkflowDefinitionError(
                    f"Duplicate step_id {step.step_id!r} in workflow {self.name!r}."
                )
            seen_ids.add(step.step_id)
            workflow_operations.add(step.operation)

        satisfied_operations: set[str] = set()
        seen_ext: set[str] = set()
        for ext_req in self.external_prerequisites:
            if not isinstance(ext_req, str):
                raise WorkflowDefinitionError(
                    f"External prerequisite must be a string, got {type(ext_req).__name__}."
                )
            if ext_req not in EXTERNAL_PREREQUISITE_TO_OPERATION:
                raise WorkflowDefinitionError(
                    f"Unknown external prerequisite {ext_req!r}. "
                    f"Allowed: {KNOWN_EXTERNAL_PREREQUISITES}."
                )
            if ext_req in seen_ext:
                raise WorkflowDefinitionError(
                    f"Duplicate external prerequisite {ext_req!r} in workflow {self.name!r}."
                )
            seen_ext.add(ext_req)

            mapped_op = EXTERNAL_PREREQUISITE_TO_OPERATION[ext_req]
            if mapped_op in workflow_operations:
                raise WorkflowDefinitionError(
                    f"Conflicting external prerequisite {ext_req!r} in workflow {self.name!r}: "
                    f"operation {mapped_op!r} is already included in the workflow steps."
                )
            satisfied_operations.add(mapped_op)

        seen_operations: set[str] = set()
        for step in self.steps:
            for prereq in STEP_PREREQUISITES.get(step.operation, ()):
                ext_satisfies = (
                    prereq in satisfied_operations and prereq not in workflow_operations
                )
                if prereq not in seen_operations and not ext_satisfies:
                    raise WorkflowDefinitionError(
                        f"Missing or out-of-order prerequisite {prereq!r} for step "
                        f"{step.step_id!r} ({step.operation}) in workflow {self.name!r}."
                    )
            seen_operations.add(step.operation)

    @staticmethod
    def _is_validation_report_valid(report: dict[str, Any]) -> bool:
        if not report:
            return False

        if "all_valid" in report:
            return report["all_valid"] is True

        results = report.get("results")
        if isinstance(results, list) and results:
            return all(
                isinstance(item, dict) and item.get("is_valid") is True
                for item in results
            )

        return False

    def validate_state_preconditions(self, state: Any) -> None:
        """Verify that actual state values satisfy every declared external prerequisite."""
        for prereq in self.external_prerequisites:
            if prereq == "document_id":
                doc_id = getattr(state, "document_id", None)
                if doc_id is None or isinstance(doc_id, bool) or str(doc_id).strip() == "":
                    raise WorkflowPreconditionError(
                        f"Workflow {self.name!r} requires a non-empty state.document_id."
                    )

            elif prereq == "selected_topic":
                topic = getattr(state, "selected_topic", None)
                if not isinstance(topic, dict) or not str(
                    topic.get("topic_name") or topic.get("name") or ""
                ).strip():
                    raise WorkflowPreconditionError(
                        f"Workflow {self.name!r} requires state.selected_topic with a topic name."
                    )

            elif prereq == "retrieved_chunks":
                chunks = getattr(state, "retrieved_chunks", None)
                if not isinstance(chunks, list) or len(chunks) == 0:
                    raise WorkflowPreconditionError(
                        f"Workflow {self.name!r} requires non-empty state.retrieved_chunks."
                    )

            elif prereq == "generated_quiz":
                quiz = getattr(state, "generated_quiz", None)
                questions = quiz.get("questions") if isinstance(quiz, dict) else None
                if not isinstance(quiz, dict) or not isinstance(questions, list) or not questions:
                    raise WorkflowPreconditionError(
                        f"Workflow {self.name!r} requires a valid state.generated_quiz with questions."
                    )

            elif prereq == "validated_quiz":
                report = getattr(state, "validation_report", None)
                quiz = getattr(state, "generated_quiz", None)
                questions = quiz.get("questions") if isinstance(quiz, dict) else None
                if (
                    not isinstance(report, dict)
                    or not self._is_validation_report_valid(report)
                    or not isinstance(questions, list)
                    or not questions
                ):
                    raise WorkflowPreconditionError(
                        f"Workflow {self.name!r} requires a passing state.validation_report "
                        "and a non-empty state.generated_quiz."
                    )

    @property
    def step_ids(self) -> list[str]:
        return [s.step_id for s in self.steps]

    @property
    def operations(self) -> list[str]:
        return [s.operation for s in self.steps]

    def get_step(self, step_id: str) -> WorkflowStep | None:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "external_prerequisites": list(self.external_prerequisites),
            "steps": [s.to_dict() for s in self.steps],
        }


def build_topic_discovery_workflow() -> QuizWorkflowDefinition:
    """Sequence for discovering structured study topics from a document's chunks."""
    return QuizWorkflowDefinition(
        name="topic_discovery",
        description="Scope to document and extract distinct topics from document chunks.",
        steps=(
            WorkflowStep(
                step_id="scope_document",
                operation="set_document",
                description="Set and isolate target document_id in workflow state.",
                required=True,
            ),
            WorkflowStep(
                step_id="extract_topics",
                operation="analyze_topics",
                description="Run TopicAnalyzer over all processed chunks for the document.",
                required=True,
            ),
        ),
    )


def build_quiz_generation_workflow(
    *,
    include_topic_selection: bool = True,
    filter_invalid_questions: bool = True,
) -> QuizWorkflowDefinition:
    """Sequence for retrieving topic evidence, generating questions, and validating them."""
    steps: list[WorkflowStep] = [
        WorkflowStep(
            step_id="scope_document",
            operation="set_document",
            description="Ensure target document_id is set and isolated.",
            required=True,
        )
    ]
    external_reqs: list[str] = []

    if include_topic_selection:
        steps.append(
            WorkflowStep(
                step_id="choose_topic",
                operation="select_topic",
                description="Select target topic and clear stale topic/quiz artifacts.",
                required=True,
            )
        )
    else:
        external_reqs.append("selected_topic")

    steps.extend(
        [
            WorkflowStep(
                step_id="fetch_topic_chunks",
                operation="retrieve_chunks",
                description="Retrieve topic- and section-scoped chunks for the document.",
                required=True,
            ),
            WorkflowStep(
                step_id="create_quiz",
                operation="generate_quiz",
                description="Generate structured questions strictly from retrieved topic chunks.",
                required=True,
            ),
            WorkflowStep(
                step_id="verify_quiz",
                operation="validate_quiz",
                description="Validate generated questions and chunk grounding against source evidence.",
                required=True,
                params={"filter_invalid": filter_invalid_questions},
            ),
        ]
    )

    return QuizWorkflowDefinition(
        name="quiz_generation",
        description="Retrieve topic evidence, generate quiz questions, and validate grounding.",
        steps=tuple(steps),
        external_prerequisites=tuple(external_reqs),
    )


def build_quiz_evaluation_workflow() -> QuizWorkflowDefinition:
    """Sequence for evaluating student submissions against an already validated quiz."""
    return QuizWorkflowDefinition(
        name="quiz_evaluation",
        description="Score student answers and compute quiz results.",
        external_prerequisites=("validated_quiz",),
        steps=(
            WorkflowStep(
                step_id="grade_answers",
                operation="evaluate_submission",
                description="Evaluate student answers using QuizEvaluator.",
                required=True,
            ),
        ),
    )


def build_full_quiz_workflow(
    *,
    include_evaluation: bool = False,
    filter_invalid_questions: bool = True,
) -> QuizWorkflowDefinition:
    """End-to-end sequence from document scoping through quiz generation/validation (and optional grading)."""
    steps: list[WorkflowStep] = [
        WorkflowStep(
            step_id="scope_document",
            operation="set_document",
            description="Set target document_id in workflow state.",
            required=True,
        ),
        WorkflowStep(
            step_id="extract_topics",
            operation="analyze_topics",
            description="Analyze document chunks to identify candidate topics.",
            required=True,
        ),
        WorkflowStep(
            step_id="choose_topic",
            operation="select_topic",
            description="Select topic for quiz generation.",
            required=True,
        ),
        WorkflowStep(
            step_id="fetch_topic_chunks",
            operation="retrieve_chunks",
            description="Retrieve supporting chunks scoped strictly to document and topic.",
            required=True,
        ),
        WorkflowStep(
            step_id="create_quiz",
            operation="generate_quiz",
            description="Generate structured quiz items from retrieved chunks.",
            required=True,
        ),
        WorkflowStep(
            step_id="verify_quiz",
            operation="validate_quiz",
            description="Validate quiz items and source-chunk grounding.",
            required=True,
            params={"filter_invalid": filter_invalid_questions},
        ),
    ]

    if include_evaluation:
        steps.append(
            WorkflowStep(
                step_id="grade_answers",
                operation="evaluate_submission",
                description="Evaluate student answers and record score summary.",
                required=True,
            )
        )

    return QuizWorkflowDefinition(
        name="full_quiz_session",
        description="End-to-end topic discovery, topic retrieval, quiz generation, validation, and optional grading.",
        steps=tuple(steps),
    )


def resolve_workflow(
    workflow_name: str,
    *,
    include_evaluation: bool = False,
    filter_invalid_questions: bool = True,
) -> QuizWorkflowDefinition:
    """Resolve a named workflow factory."""
    key = str(workflow_name or "").strip().lower()
    if key == "topic_discovery":
        return build_topic_discovery_workflow()
    if key == "quiz_generation":
        return build_quiz_generation_workflow(
            filter_invalid_questions=filter_invalid_questions
        )
    if key == "quiz_evaluation":
        return build_quiz_evaluation_workflow()
    if key in ("full_quiz_session", "end_to_end"):
        return build_full_quiz_workflow(
            include_evaluation=include_evaluation,
            filter_invalid_questions=filter_invalid_questions,
        )
    raise WorkflowDefinitionError(f"Unknown workflow name: {workflow_name!r}.")


def list_workflow_steps(workflow: QuizWorkflowDefinition) -> list[str]:
    """Return human-readable ordered step labels for inspection or logging."""
    return [f"{i + 1}. {step.step_id} ({step.operation})" for i, step in enumerate(workflow.steps)]