
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.database import get_db_session
from app.core.security import get_current_user

from app.models.answer import Answer
from app.models.attempt import QuizAttempt
from app.models.question import Question
from app.models.quiz import Quiz
from app.models.topic import Topic
from app.models.user import User


router = APIRouter(
    prefix="/reports",
    tags=["Reports"],
)


def get_completed_attempt(
    db: Session,
    attempt_id: int,
    user_id: int,
) -> QuizAttempt:
    """
    Retrieve a completed attempt belonging to the current user.
    """

    statement = select(QuizAttempt).where(
        QuizAttempt.id == attempt_id,
        QuizAttempt.user_id == user_id,
    )

    attempt = db.scalar(statement)

    if attempt is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Attempt not found.",
        )

    if attempt.submitted_at is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A report is available only after submitting the quiz.",
        )

    return attempt


def build_report(
    db: Session,
    attempt: QuizAttempt,
) -> dict[str, Any]:
    """
    Calculate report metrics from the submitted answers.
    """

    answer_statement = (
        select(Answer, Question)
        .join(
            Question,
            Answer.question_id == Question.id,
        )
        .where(Answer.attempt_id == attempt.id)
        .order_by(Question.position.asc())
    )

    answer_rows = db.execute(answer_statement).all()

    total_questions = len(answer_rows)

    answered_questions = sum(
        1
        for answer, _ in answer_rows
        if answer.selected_option is not None
        or answer.response_text is not None
    )

    correct_answers = sum(
        1
        for answer, _ in answer_rows
        if answer.is_correct is True
    )

    incorrect_answers = sum(
        1
        for answer, _ in answer_rows
        if answer.is_correct is False
    )

    unanswered_questions = total_questions - answered_questions

    accuracy = (
        round((correct_answers / answered_questions) * 100, 2)
        if answered_questions > 0
        else 0.0
    )

    topic_statement = (
        select(Topic)
        .join(Quiz, Quiz.topic_id == Topic.id)
        .where(Quiz.id == attempt.quiz_id)
    )

    topic = db.scalar(topic_statement)

    question_details = []

    for answer, question in answer_rows:
        question_details.append(
            {
                "question_id": question.id,
                "position": question.position,
                "question_type": question.question_type,
                "prompt": question.prompt,
                "selected_option": answer.selected_option,
                "response_text": answer.response_text,
                "is_correct": answer.is_correct,
                "score": answer.score,
                "feedback": answer.feedback,
                "answered_at": answer.answered_at,
            }
        )

    return {
        "attempt_id": attempt.id,
        "quiz_id": attempt.quiz_id,
        "topic": (
            {
                "topic_id": topic.id,
                "name": topic.name,
            }
            if topic is not None
            else None
        ),
        "performance": {
            "total_questions": total_questions,
            "answered_questions": answered_questions,
            "unanswered_questions": unanswered_questions,
            "correct_answers": correct_answers,
            "incorrect_answers": incorrect_answers,
            "accuracy_percentage": accuracy,
            "score": attempt.score,
        },
        "timing": {
            "started_at": attempt.started_at,
            "submitted_at": attempt.submitted_at,
        },
        "questions": question_details,
    }


@router.get(
    "",
    status_code=status.HTTP_200_OK,
)
def get_my_reports(
    db: Session = Depends(get_db_session),
    current_user: User = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """
    Retrieve reports for all completed attempts belonging to the user.
    """

    statement = (
        select(QuizAttempt)
        .where(
            QuizAttempt.user_id == current_user.id,
            QuizAttempt.submitted_at.is_not(None),
        )
        .order_by(QuizAttempt.submitted_at.desc())
    )

    attempts = db.scalars(statement).all()

    return [
        build_report(db, attempt)
        for attempt in attempts
    ]


@router.get(
    "/{attempt_id}",
    status_code=status.HTTP_200_OK,
)
def get_attempt_report(
    attempt_id: int,
    db: Session = Depends(get_db_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Retrieve the performance report for one completed attempt.
    """

    attempt = get_completed_attempt(
        db=db,
        attempt_id=attempt_id,
        user_id=current_user.id,
    )

    return build_report(db, attempt)
