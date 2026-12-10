
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db_session
from app.core.security import get_current_user

from app.models.document import Document
from app.models.topic import Topic
from app.models.user import User


router = APIRouter(
    prefix="/agent",
    tags=["AI Agent"],
)


def verify_document_ownership(
    db: Session,
    document_id: int,
    user_id: int,
) -> Document:
    """
    Verify that the document belongs to the current user.
    """

    statement = select(Document).where(
        Document.id == document_id,
        Document.owner_id == user_id,
    )

    document = db.scalar(statement)

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    if document.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is not ready for AI processing.",
        )

    return document


def verify_topic_belongs_to_document(
    db: Session,
    topic_id: int,
    document_id: int,
) -> Topic:
    """
    Verify that the requested topic belongs to the selected document.
    """

    statement = select(Topic).where(
        Topic.id == topic_id,
        Topic.document_id == document_id,
    )

    topic = db.scalar(statement)

    if topic is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Topic not found in the selected document.",
        )

    return topic


@router.post(
    "/chat",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
def chat_with_agent(
    payload: dict[str, Any],
    db: Session = Depends(get_db_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Send a question to the AI study agent.

    Expected payload:
    {
        "document_id": 1,
        "question": "Explain the concept of normalization",
        "topic_id": 2
    }

    topic_id is optional.
    """

    document_id = payload.get("document_id")
    question = payload.get("question")
    topic_id = payload.get("topic_id")

    if not isinstance(document_id, int) or isinstance(document_id, bool) or document_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A valid document_id is required.",
        )

    if not isinstance(question, str) or not question.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question cannot be empty.",
        )

    if len(question) > 5000:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question cannot exceed 5000 characters.",
        )

    verify_document_ownership(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if topic_id is not None:
        if not isinstance(topic_id, int) or isinstance(topic_id, bool) or topic_id <= 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid topic_id.",
            )

        verify_topic_belongs_to_document(
            db=db,
            topic_id=topic_id,
            document_id=document_id,
        )

    # TODO: Integrate with the AI agent service.
    # Expected input:
    # document_id, question, topic_id, user_id
    #
    # Expected response:
    # answer, citations, source_chunks

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="AI chat service integration is pending.",
    )


@router.post(
    "/explain",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
def explain_topic(
    payload: dict[str, Any],
    db: Session = Depends(get_db_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Request an explanation of a topic.

    Expected payload:
    {
        "document_id": 1,
        "topic_id": 2,
        "difficulty": "beginner"
    }
    """

    document_id = payload.get("document_id")
    topic_id = payload.get("topic_id")
    difficulty = payload.get("difficulty", "beginner")

    if not isinstance(document_id, int) or isinstance(document_id, bool) or document_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A valid document_id is required.",
        )

    if not isinstance(topic_id, int) or isinstance(topic_id, bool) or topic_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A valid topic_id is required.",
        )

    if difficulty not in {"beginner", "intermediate", "advanced"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Difficulty must be beginner, intermediate, or advanced.",
        )

    verify_document_ownership(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    verify_topic_belongs_to_document(
        db=db,
        topic_id=topic_id,
        document_id=document_id,
    )

    # TODO: Integrate with the AI explanation service.
    # Expected input:
    # document_id, topic_id, difficulty, user_id
    #
    # Expected response:
    # explanation, examples, citations

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="AI explanation service integration is pending.",
    )


@router.post(
    "/summarize",
    status_code=status.HTTP_501_NOT_IMPLEMENTED,
)
def summarize_document(
    payload: dict[str, Any],
    db: Session = Depends(get_db_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Request a summary of a document.

    Expected payload:
    {
        "document_id": 1,
        "topic_id": 2
    }

    topic_id is optional. If omitted, summarize the entire document.
    """

    document_id = payload.get("document_id")
    topic_id = payload.get("topic_id")

    if not isinstance(document_id, int) or isinstance(document_id, bool) or document_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A valid document_id is required.",
        )

    verify_document_ownership(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if topic_id is not None:
        if not isinstance(topic_id, int) or isinstance(topic_id, bool) or topic_id <= 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid topic_id.",
            )

        verify_topic_belongs_to_document(
            db=db,
            topic_id=topic_id,
            document_id=document_id,
        )

    # TODO: Integrate with the document summarization service.
    # Expected input:
    # document_id, topic_id, user_id
    #
    # Expected response:
    # summary, key_points, citations

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="AI summarization service integration is pending.",
    )
