
from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db_session
from app.core.security import get_current_user

from app.models.answer import Answer
from app.models.attempt import QuizAttempt
from app.models.question import Question
from app.models.user import User


router = APIRouter(
    prefix="/attempts",
    tags=["Attempts"],
)


def get_owned_attempt(
    db: Session,
    attempt_id: int,
    user_id: int,
) -> QuizAttempt:
    """
    Retrieve an attempt only if it belongs to the current user.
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

    return attempt


def serialize_attempt_summary(
    attempt: QuizAttempt,
) -> dict[str, Any]:
    """
    Serialize basic attempt information.
    """

    return {
        "attempt_id": attempt.id,
        "quiz_id": attempt.quiz_id,
        "status": attempt.status,
        "score": attempt.score,
        "started_at": attempt.started_at,
        "submitted_at": attempt.submitted_at,
    }


@router.get(
    "",
    status_code=status.HTTP_200_OK,
)
def get_my_attempts(
    db: Session = Depends(get_db_session),
    current_user: User = Depends(get_current_user),
) -> list[dict[str, Any]]:
    """
    Get all quiz attempts belonging to the current user.
    """

    statement = (
        select(QuizAttempt)
        .where(QuizAttempt.user_id == current_user.id)
        .order_by(QuizAttempt.started_at.desc())
    )

    attempts = db.scalars(statement).all()

    return [
        serialize_attempt_summary(attempt)
        for attempt in attempts
    ]


@router.get(
    "/{attempt_id}",
    status_code=status.HTTP_200_OK,
)
def get_attempt_details(
    attempt_id: int,
    db: Session = Depends(get_db_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Get an attempt and its associated answers.

    Correctness information is included only after submission.
    Correct answers and explanations are not exposed here.
    """

    attempt = get_owned_attempt(
        db=db,
        attempt_id=attempt_id,
        user_id=current_user.id,
    )

    statement = (
        select(Answer, Question)
        .join(
            Question,
            Answer.question_id == Question.id,
        )
        .where(Answer.attempt_id == attempt.id)
        .order_by(Question.position.asc())
    )

    answer_rows = db.execute(statement).all()

    is_submitted = attempt.submitted_at is not None

    answers = []

    for answer, question in answer_rows:
        answer_data = {
            "question_id": question.id,
            "position": question.position,
            "question_type": question.question_type,
            "prompt": question.prompt,
            "selected_option": answer.selected_option,
            "response_text": answer.response_text,
            "answered_at": answer.answered_at,
        }

        if is_submitted:
            answer_data["is_correct"] = answer.is_correct
            answer_data["score"] = answer.score
            answer_data["feedback"] = answer.feedback

        answers.append(answer_data)

    return {
        **serialize_attempt_summary(attempt),
        "answers": answers,
    }
