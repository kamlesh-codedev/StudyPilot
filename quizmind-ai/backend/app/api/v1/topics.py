
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db_session
from app.core.security import get_current_user

from app.models.user import User
from app.models.document import Document
from app.models.topic import Topic


router = APIRouter(
    prefix="/topics",
    tags=["Topics"],
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_owned_topic(
    topic_id: int,
    user_id: int,
    db: Session,
) -> Topic:
    """
    Retrieve a topic only if its parent document
    belongs to the authenticated user.
    """

    statement = (
        select(Topic)
        .join(Document, Topic.document_id == Document.id)
        .where(
            Topic.id == topic_id,
            Document.owner_id == user_id,
        )
    )

    topic = db.scalar(statement)

    if topic is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Topic not found.",
        )

    return topic


def serialize_topic(topic: Topic) -> dict:
    """Convert a Topic model into a safe API response."""

    return {
        "topic_id": topic.id,
        "document_id": topic.document_id,
        "parent_topic_id": topic.parent_topic_id,
        "name": topic.name,
        "description": topic.description,
    }


# --------------------------------------------------
# 1. GET TOPIC BY ID
# --------------------------------------------------

@router.get("/{topic_id}")
def retrieve_topic(
    topic_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve a particular topic belonging to
    a document owned by the authenticated user.
    """

    topic = get_owned_topic(
        topic_id=topic_id,
        user_id=current_user.id,
        db=db,
    )

    return {
        "success": True,
        "message": "Topic retrieved successfully.",
        "data": serialize_topic(topic),
    }


# --------------------------------------------------
# 2. GET SUBTOPICS
# --------------------------------------------------

@router.get("/{topic_id}/subtopics")
def retrieve_subtopics(
    topic_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve all direct subtopics of a topic.
    """

    # Verify that the parent topic belongs to the user.
    parent_topic = get_owned_topic(
        topic_id=topic_id,
        user_id=current_user.id,
        db=db,
    )

    statement = (
        select(Topic)
        .where(Topic.parent_topic_id == parent_topic.id)
        .order_by(Topic.id)
    )

    subtopics = db.scalars(statement).all()

    return {
        "success": True,
        "message": "Subtopics retrieved successfully.",
        "data": [
            serialize_topic(topic)
            for topic in subtopics
        ],
    }
