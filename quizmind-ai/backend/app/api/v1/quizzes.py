
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    status,
)
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.database import get_db_session
from app.core.security import get_current_user

from app.models.user import User
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.topic import Topic
from app.models.quiz import Quiz
from app.models.question import Question
from app.models.attempt import QuizAttempt
from app.models.answer import Answer
from app.services.llm.llm_client import create_gemini_json_caller
from app.services.quiz_service.persistence import (
    evaluator_question,
    generated_question_values,
    resolve_submitted_option,
)
from app.services.quiz_service.adaptive_learning import (
    adjusted_generated_counts,
    allocate_question_counts,
    analyze_learning_progress,
    build_concept_buckets,
    select_reusable_questions,
)
from app.services.quiz_service.quiz_evaluator import (
    QuizEvaluationError,
    QuizEvaluator,
)
from app.services.quiz_service.quiz_generator import (
    QuizGenerationError,
    QuizGenerator,
)


router = APIRouter(
    prefix="/quizzes",
    tags=["Quizzes"],
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_owned_quiz(
    quiz_id: int,
    user_id: int,
    db: Session,
) -> Quiz:
    """
    Retrieve a quiz only if its associated document
    belongs to the authenticated user.
    """

    statement = (
        select(Quiz)
        .join(Topic, Quiz.topic_id == Topic.id)
        .join(Document, Topic.document_id == Document.id)
        .where(
            Quiz.id == quiz_id,
            Document.owner_id == user_id,
        )
        .options(selectinload(Quiz.questions))
    )

    quiz = db.scalar(statement)

    if quiz is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Quiz not found.",
        )

    return quiz


def serialize_question_for_student(question) -> dict:
    """
    Return question information without exposing answer keys
    or explanations before submission.
    """

    return {
        "question_id": question.id,
        "position": question.position,
        "question_type": question.question_type,
        "prompt": question.prompt,
        "options": question.options,
    }


def serialize_quiz_for_student(quiz: Quiz) -> dict:
    """Serialize a quiz without exposing correct answers."""

    return {
        "quiz_id": quiz.id,
        "topic_id": quiz.topic_id,
        "quiz_type": quiz.quiz_type,
        "difficulty": quiz.difficulty,
        "created_at": (
            quiz.created_at.isoformat()
            if quiz.created_at
            else None
        ),
        "questions": [
            serialize_question_for_student(question)
            for question in sorted(
                quiz.questions,
                key=lambda item: item.position,
            )
        ],
    }


# --------------------------------------------------
# 1. GENERATE QUIZ
# --------------------------------------------------

@router.post(
    "/generate",
    status_code=status.HTTP_201_CREATED,
)
def generate_quiz(
    payload: dict = Body(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Generate and source-validate a quiz for a topic belonging to the user.
    """

    document_id = payload.get("document_id")
    topic_id = payload.get("topic_id")
    difficulty = payload.get("difficulty")
    question_count = payload.get("question_count")

    # Validate required fields.
    if (
        not isinstance(document_id, int)
        or isinstance(document_id, bool)
        or document_id <= 0
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A valid document_id is required.",
        )

    if (
        not isinstance(topic_id, int)
        or isinstance(topic_id, bool)
        or topic_id <= 0
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A valid topic_id is required.",
        )

    if difficulty is not None:
        if not isinstance(difficulty, str) or difficulty.lower() not in {
            "easy",
            "medium",
            "hard",
        }:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Difficulty must be easy, medium, or hard.",
            )
        difficulty = difficulty.lower()

    if (
        not isinstance(question_count, int)
        or isinstance(question_count, bool)
        or not 1 <= question_count <= 20
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question count must be between 1 and 20.",
        )

    question_types = payload.get("question_types")
    if question_types is not None and (
        not isinstance(question_types, list)
        or not question_types
        or not all(
            isinstance(question_type, str)
            and question_type in {"mcq", "true_false", "short_answer"}
            for question_type in question_types
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="question_types must be a non-empty list of supported types.",
        )

    # Verify document ownership.
    document_statement = select(Document).where(
        Document.id == document_id,
        Document.owner_id == current_user.id,
    )

    document = db.scalar(document_statement)

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    if document.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document processing is not completed.",
        )

    # Verify that the topic belongs to the specified document.
    topic_statement = select(Topic).where(
        Topic.id == topic_id,
        Topic.document_id == document_id,
    )

    topic = db.scalar(topic_statement)

    if topic is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Topic not found in the specified document.",
        )

    source_chunk_indices = sorted(
        {
            int(index)
            for index in (topic.source_chunk_indices or [])
            if not isinstance(index, bool)
        }
    )
    if not source_chunk_indices:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The selected topic has no source chunks for quiz generation.",
        )

    evidence_statement = (
        select(DocumentChunk)
        .where(
            DocumentChunk.document_id == document_id,
            DocumentChunk.chunk_index.in_(source_chunk_indices),
        )
        .order_by(DocumentChunk.chunk_index)
    )
    evidence_rows = db.scalars(evidence_statement).all()
    if len(evidence_rows) != len(source_chunk_indices):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The selected topic's source chunks are incomplete.",
        )

    try:
        llm_caller = create_gemini_json_caller()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    previous_questions = db.scalars(
        select(Question)
        .join(Quiz, Quiz.id == Question.quiz_id)
        .where(Quiz.topic_id == topic.id)
    ).all()
    existing_prompts = [question.prompt for question in previous_questions]
    evidence_chunks = [
        {
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "section_title": chunk.section_title,
            "content": chunk.content,
        }
        for chunk in evidence_rows
    ]
    section_by_chunk = {
        chunk.chunk_index: str(chunk.section_title or "General")
        for chunk in evidence_rows
    }

    learning_profile: dict[str, dict[str, Any]] = {}
    outcomes_by_question: dict[int, list[bool]] = {}
    if previous_questions:
        history_statement = (
            select(QuizAttempt, Question, Answer)
            .join(Quiz, Quiz.id == QuizAttempt.quiz_id)
            .join(Question, Question.quiz_id == Quiz.id)
            .join(
                Answer,
                (Answer.attempt_id == QuizAttempt.id)
                & (Answer.question_id == Question.id),
            )
            .where(
                Quiz.topic_id == topic.id,
                QuizAttempt.user_id == current_user.id,
                QuizAttempt.submitted_at.is_not(None),
            )
            .order_by(
                QuizAttempt.submitted_at.asc(),
                QuizAttempt.id.asc(),
                Question.position.asc(),
            )
        )
        history_rows = db.execute(history_statement).all()
        attempts_by_id: dict[int, dict[str, Any]] = {}
        for attempt, question, answer in history_rows:
            attempt_data = attempts_by_id.setdefault(
                attempt.id,
                {"submitted_at": attempt.submitted_at, "answers": []},
            )
            attempt_data["answers"].append(
                {
                    "is_correct": answer.is_correct,
                    "source_chunk_indices": question.source_chunk_indices or [],
                }
            )
            if isinstance(answer.is_correct, bool):
                outcomes_by_question.setdefault(question.id, []).append(
                    answer.is_correct
                )

        learning_profile = analyze_learning_progress(
            list(attempts_by_id.values()),
            section_by_chunk,
            topic.name,
        )

    try:
        if learning_profile:
            concept_buckets = build_concept_buckets(
                evidence_chunks,
                learning_profile,
            )
            allocated_counts = allocate_question_counts(
                question_count,
                list(concept_buckets),
            )
            reuse_limit = (
                min(question_count - 1, max(1, question_count // 4))
                if question_count > 1 and "weak" in allocated_counts
                else 0
            )
            reusable_questions = select_reusable_questions(
                previous_questions,
                outcomes_by_question,
                learning_profile,
                section_by_chunk,
                min(reuse_limit, allocated_counts.get("weak", 0)),
                set(question_types) if question_types is not None else None,
            )
            questions = []
            for question in reusable_questions:
                previous = evaluator_question(question)
                questions.append(
                    {
                        "question_id": f"Q{len(questions) + 1}",
                        "question_type": previous["question_type"],
                        "question": previous["question"],
                        "options": previous["options"],
                        "correct_answer": previous["correct_answer"],
                        "explanation": previous["explanation"],
                        "source_chunk_indices": previous["source_chunk_indices"],
                    }
                )

            generated_counts = adjusted_generated_counts(
                allocated_counts,
                len(reusable_questions),
            )
            generator = QuizGenerator(llm_caller=llm_caller)
            for bucket_name, target_count in generated_counts.items():
                if target_count <= 0:
                    continue
                bucket = concept_buckets[bucket_name]
                concept_names = bucket["concepts"]
                focus = (
                    f"Prioritize these {bucket_name} concepts in listed order: "
                    f"{', '.join(concept_names)}."
                    if concept_names
                    else f"Create important general review questions for {topic.name}."
                )
                description = " ".join(
                    part for part in (topic.description or "", focus) if part
                )
                generated_batch = generator.generate(
                    document_id=document_id,
                    topic={
                        "topic_id": topic.id,
                        "topic_name": topic.name,
                        "description": description,
                    },
                    chunks=bucket["chunks"],
                    num_questions=target_count,
                    question_types=question_types,
                    existing_questions=existing_prompts,
                    difficulty=difficulty,
                )
                for question in generated_batch["questions"]:
                    question["question_id"] = f"Q{len(questions) + 1}"
                    questions.append(question)
                    existing_prompts.append(question["question"])

            generated = {
                "questions": questions,
            }
        else:
            generated = QuizGenerator(llm_caller=llm_caller).generate(
                document_id=document_id,
                topic={
                    "topic_id": topic.id,
                    "topic_name": topic.name,
                    "description": topic.description,
                },
                chunks=evidence_chunks,
                num_questions=question_count,
                question_types=question_types,
                existing_questions=existing_prompts,
                difficulty=difficulty,
            )
        validation = QuizEvaluator(llm_caller=llm_caller).validate_quiz(
            document_id=document_id,
            questions=generated["questions"],
            evidence_chunks=evidence_chunks,
        )
    except (QuizGenerationError, QuizEvaluationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI quiz generation or source validation failed: {exc}",
        ) from exc

    validation_by_id = {
        result["question_id"]: result
        for result in validation["results"]
    }
    accepted_questions = [
        question
        for question in generated["questions"]
        if validation_by_id.get(question["question_id"], {}).get("is_valid")
    ]
    if not accepted_questions:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The AI could not produce a quiz grounded in the selected topic.",
        )

    quiz = Quiz(
        topic_id=topic.id,
        quiz_type="adaptive" if learning_profile else "standard",
        difficulty=difficulty,
        questions=[
            Question(
                position=position,
                grounding_validation_passed=True,
                **generated_question_values(question),
            )
            for position, question in enumerate(accepted_questions, start=1)
        ],
    )
    db.add(quiz)
    db.commit()
    db.refresh(quiz)

    return {
        "success": True,
        "message": "Quiz generated and source-validated successfully.",
        "data": serialize_quiz_for_student(quiz),
    }


# --------------------------------------------------
# 2. GET QUIZ BY ID
# --------------------------------------------------

@router.get("/{quiz_id}")
def retrieve_quiz(
    quiz_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve a quiz belonging to the authenticated user.

    Correct answers and explanations are not included.
    """

    quiz = get_owned_quiz(
        quiz_id=quiz_id,
        user_id=current_user.id,
        db=db,
    )

    return {
        "success": True,
        "message": "Quiz retrieved successfully.",
        "data": serialize_quiz_for_student(quiz),
    }


@router.get("/{quiz_id}/proof")
def get_quiz_proof(
    quiz_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """Return source excerpts and persisted grounding checks, without answer keys."""
    quiz = get_owned_quiz(
        quiz_id=quiz_id,
        user_id=current_user.id,
        db=db,
    )
    topic = db.get(Topic, quiz.topic_id)
    if topic is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The quiz topic no longer exists.",
        )

    source_indices = sorted(
        {
            int(index)
            for question in quiz.questions
            for index in (question.source_chunk_indices or [])
            if not isinstance(index, bool)
        }
    )
    evidence_rows = []
    if source_indices:
        evidence_rows = db.scalars(
            select(DocumentChunk).where(
                DocumentChunk.document_id == topic.document_id,
                DocumentChunk.chunk_index.in_(source_indices),
            )
        ).all()
    evidence_by_index = {
        chunk.chunk_index: chunk
        for chunk in evidence_rows
    }
    missing_indices = set(source_indices) - set(evidence_by_index)
    if missing_indices:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Some quiz source chunks are no longer available.",
        )

    proof_questions = []
    all_validated = bool(quiz.questions)
    for question in sorted(quiz.questions, key=lambda item: item.position):
        question_sources = [
            evidence_by_index[index]
            for index in question.source_chunk_indices or []
            if index in evidence_by_index
        ]
        question_validated = (
            question.grounding_validation_passed and bool(question_sources)
        )
        all_validated = all_validated and question_validated
        proof_questions.append(
            {
                "question_id": question.id,
                "position": question.position,
                "prompt": question.prompt,
                "grounding_validation_passed": question_validated,
                "source_chunks": [
                    {
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "section_title": chunk.section_title,
                        "content_type": chunk.content_type,
                        "excerpt": chunk.content[:1000],
                        "excerpt_truncated": len(chunk.content) > 1000,
                    }
                    for chunk in question_sources
                ],
            }
        )

    return {
        "success": True,
        "message": "Quiz source evidence retrieved successfully.",
        "data": {
            "quiz_id": quiz.id,
            "topic_id": quiz.topic_id,
            "validation_method": "AI source-grounding check during generation",
            "all_questions_validated": all_validated,
            "questions": proof_questions,
        },
    }


@router.post(
    "/{quiz_id}/attempts",
    status_code=status.HTTP_201_CREATED,
)
def start_quiz_attempt(
    quiz_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """Create an in-progress attempt so elapsed time is measured correctly."""
    quiz = get_owned_quiz(
        quiz_id=quiz_id,
        user_id=current_user.id,
        db=db,
    )
    if not quiz.questions:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A quiz without questions cannot be started.",
        )

    attempt = QuizAttempt(
        quiz_id=quiz.id,
        user_id=current_user.id,
        status="in_progress",
        started_at=datetime.now(timezone.utc),
    )
    db.add(attempt)
    db.commit()
    db.refresh(attempt)
    return {
        "success": True,
        "message": "Quiz attempt started successfully.",
        "data": {
            "attempt_id": attempt.id,
            "quiz_id": attempt.quiz_id,
            "status": attempt.status,
            "started_at": attempt.started_at,
        },
    }


# --------------------------------------------------
# 3. SUBMIT QUIZ ANSWERS
# --------------------------------------------------

@router.post("/{quiz_id}/submit")
def submit_quiz(
    quiz_id: int,
    payload: dict = Body(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Submit and evaluate answers, then persist the completed attempt.

    Include an in-progress attempt_id to preserve the original start time.
    If omitted, a new attempt is created and completed in this request.
    """

    quiz = get_owned_quiz(
        quiz_id=quiz_id,
        user_id=current_user.id,
        db=db,
    )

    raw_attempt_id = payload.get("attempt_id")
    attempt: QuizAttempt | None = None
    if raw_attempt_id is not None:
        if (
            not isinstance(raw_attempt_id, int)
            or isinstance(raw_attempt_id, bool)
            or raw_attempt_id <= 0
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="attempt_id must be a positive integer.",
            )
        attempt = db.scalar(
            select(QuizAttempt).where(
                QuizAttempt.id == raw_attempt_id,
                QuizAttempt.quiz_id == quiz.id,
                QuizAttempt.user_id == current_user.id,
            )
        )
        if attempt is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="In-progress attempt not found.",
            )
        if attempt.status != "in_progress" or attempt.submitted_at is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This quiz attempt has already been completed.",
            )

    answers = payload.get("answers")

    if not isinstance(answers, list):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="answers must be a list.",
        )

    valid_question_ids = {
        question.id for question in quiz.questions
    }

    questions_by_id = {
        question.id: question
        for question in quiz.questions
    }
    submitted_answers: dict[int, dict[str, str]] = {}

    for answer in answers:
        if not isinstance(answer, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Each answer must be an object.",
            )

        question_id = answer.get("question_id")

        if (
            not isinstance(question_id, int)
            or isinstance(question_id, bool)
            or question_id not in valid_question_ids
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="An answer contains an invalid question_id.",
            )

        if question_id in submitted_answers:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Duplicate answers for the same question are not allowed.",
            )

        selected_option = answer.get("selected_option")
        response_text = answer.get("response_text")

        if selected_option is not None and not isinstance(
            selected_option, str
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="selected_option must be a string.",
            )

        if response_text is not None and not isinstance(
            response_text, str
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="response_text must be a string.",
            )

        if selected_option is not None and response_text is not None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide either selected_option or response_text, not both.",
            )

        if selected_option is None and response_text is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Each answer must contain a selected_option or response_text.",
            )

        question = questions_by_id[question_id]
        normalized_answer: dict[str, str] = {}
        if selected_option is not None:
            if not selected_option.strip():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="selected_option cannot be empty.",
                )
            if question.question_type == "short_answer":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Short-answer questions require response_text.",
                )
            try:
                student_answer = resolve_submitted_option(
                    question,
                    selected_option.strip(),
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(exc),
                ) from exc
            normalized_answer["selected_option"] = selected_option.strip()
            normalized_answer["student_answer"] = student_answer
        else:
            if question.question_type != "short_answer":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Choice questions require selected_option.",
                )
            response_text = response_text.strip()
            if not response_text:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="response_text cannot be empty.",
                )
            if len(response_text) > 10_000:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="response_text cannot exceed 10000 characters.",
                )
            normalized_answer["response_text"] = response_text
            normalized_answer["student_answer"] = response_text
        submitted_answers[question_id] = normalized_answer

    topic = db.get(Topic, quiz.topic_id)
    if topic is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The quiz topic no longer exists.",
        )

    cited_chunk_indices = sorted(
        {
            int(index)
            for question in quiz.questions
            for index in (question.source_chunk_indices or [])
            if not isinstance(index, bool)
        }
    )
    if not cited_chunk_indices:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The quiz has no persisted source evidence for evaluation.",
        )

    evidence_rows = db.scalars(
        select(DocumentChunk).where(
            DocumentChunk.document_id == topic.document_id,
            DocumentChunk.chunk_index.in_(cited_chunk_indices),
        )
    ).all()
    if len(evidence_rows) != len(cited_chunk_indices):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The quiz's source evidence is incomplete.",
        )

    has_short_answers = any(
        question.question_type == "short_answer"
        and submitted_answers.get(question.id, {}).get("student_answer")
        for question in quiz.questions
    )
    try:
        llm_caller = create_gemini_json_caller() if has_short_answers else None
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    evidence_chunks = [
        {
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "section_title": chunk.section_title,
            "content": chunk.content,
        }
        for chunk in evidence_rows
    ]
    evaluator = QuizEvaluator(llm_caller=llm_caller)
    try:
        evaluation = evaluator.evaluate_submission(
            document_id=topic.document_id,
            questions=[
                evaluator_question(question)
                for question in quiz.questions
            ],
            submissions=[
                {
                    "question_id": str(question.id),
                    "student_answer": submitted_answers.get(
                        question.id, {}
                    ).get("student_answer", ""),
                }
                for question in quiz.questions
            ],
            evidence_chunks=evidence_chunks,
        )
    except (QuizEvaluationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Quiz evaluation failed: {exc}",
        ) from exc

    results_by_id = {
        int(result["question_id"]): result
        for result in evaluation["results"]
    }
    now = datetime.now(timezone.utc)
    if attempt is None:
        attempt = QuizAttempt(
            quiz_id=quiz.id,
            user_id=current_user.id,
            status="in_progress",
            started_at=now,
        )
        db.add(attempt)
    db.flush()
    attempt.status = "submitted"
    attempt.score = Decimal(str(evaluation["percentage"]))
    attempt.submitted_at = now

    for question in quiz.questions:
        submitted = submitted_answers.get(question.id, {})
        result = results_by_id[question.id]
        db.add(
            Answer(
                attempt_id=attempt.id,
                question_id=question.id,
                selected_option=submitted.get("selected_option"),
                response_text=submitted.get("response_text"),
                is_correct=result["is_correct"],
                score=Decimal(str(result["score"])),
                feedback=result["feedback"],
            )
        )

    db.commit()
    db.refresh(attempt)
    return {
        "success": True,
        "message": "Quiz submitted and evaluated successfully.",
        "data": {
            "attempt_id": attempt.id,
            "quiz_id": quiz.id,
            "status": attempt.status,
            "score": float(attempt.score or 0),
            "passed": evaluation["passed"],
            "correct_count": evaluation["correct_count"],
            "total_questions": evaluation["total_questions"],
            "results": evaluation["results"],
        },
    }
