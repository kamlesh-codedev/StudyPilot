
from pathlib import PureWindowsPath

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db_session
from app.core.security import get_current_user
from app.models.user import User
from app.models.document import Document
from app.models.topic import Topic
from app.services.document_service.processor import process_document
from app.services.document_service.storage import (
    PDFUploadTooLargeError,
    store_pdf_upload,
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_owned_document(
    document_id: int,
    user_id: int,
    db: Session,
) -> Document:
    """
    Retrieve a document only if it belongs to the
    authenticated user.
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

    return document


def serialize_document(document: Document) -> dict:
    """
    Convert a Document model into a safe API response.

    Internal storage information is not exposed.
    """

    return {
        "document_id": document.id,
        "filename": document.filename,
        "status": document.status,
        "error_message": document.error_message,
        "created_at": (
            document.created_at.isoformat()
            if document.created_at
            else None
        ),
    }


def serialize_topic(topic: Topic) -> dict:
    """Convert a Topic model into an API response."""

    return {
        "topic_id": topic.id,
        "document_id": topic.document_id,
        "parent_topic_id": topic.parent_topic_id,
        "name": topic.name,
        "description": topic.description,
    }


# --------------------------------------------------
# 1. UPLOAD DOCUMENT
# --------------------------------------------------

@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Store a PDF, create its pending record, and schedule processing.
    """

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    filename = PureWindowsPath(file.filename).name
    filename = "".join(
        character
        for character in filename
        if ord(character) >= 32 and ord(character) != 127
    ).strip()
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are allowed.",
        )

    # Validate PDF signature.
    signature = await file.read(5)
    await file.seek(0)

    if signature != b"%PDF-":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file.",
        )

    try:
        storage_key, storage_path, _size = await store_pdf_upload(file)
    except PDFUploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc

    document = Document(
        owner_id=current_user.id,
        filename=filename[:255],
        storage_key=storage_key,
        status="pending",
    )
    try:
        db.add(document)
        db.commit()
        db.refresh(document)
    except Exception:
        db.rollback()
        storage_path.unlink(missing_ok=True)
        raise

    background_tasks.add_task(
        process_document,
        document.id,
        storage_key,
    )
    return {
        "success": True,
        "message": "PDF uploaded; document processing has started.",
        "data": serialize_document(document),
    }


# --------------------------------------------------
# 2. GET ALL DOCUMENTS
# --------------------------------------------------

@router.get("")
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve all documents belonging to the authenticated user.
    """

    statement = (
        select(Document)
        .where(Document.owner_id == current_user.id)
        .order_by(Document.created_at.desc())
    )

    documents = db.scalars(statement).all()

    return {
        "success": True,
        "message": "Documents retrieved successfully.",
        "data": [
            serialize_document(document)
            for document in documents
        ],
    }


# --------------------------------------------------
# 3. GET DOCUMENT BY ID
# --------------------------------------------------

@router.get("/{document_id}")
def retrieve_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve a particular document belonging to the user.
    """

    document = get_owned_document(
        document_id=document_id,
        user_id=current_user.id,
        db=db,
    )

    return {
        "success": True,
        "message": "Document retrieved successfully.",
        "data": serialize_document(document),
    }


# --------------------------------------------------
# 4. GET DOCUMENT PROCESSING STATUS
# --------------------------------------------------

@router.get("/{document_id}/status")
def get_document_status(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve the processing status of a document.
    """

    document = get_owned_document(
        document_id=document_id,
        user_id=current_user.id,
        db=db,
    )

    return {
        "success": True,
        "message": "Document status retrieved successfully.",
        "data": {
            "document_id": document.id,
            "status": document.status,
            "error_message": document.error_message,
        },
    }


# --------------------------------------------------
# 5. GET TOPICS IDENTIFIED IN A DOCUMENT
# --------------------------------------------------

@router.get("/{document_id}/topics")
def retrieve_document_topics(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
):
    """
    Retrieve topics identified in a processed document.
    """

    document = get_owned_document(
        document_id=document_id,
        user_id=current_user.id,
        db=db,
    )

    if document.status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document processing is not completed.",
        )

    statement = (
        select(Topic)
        .where(Topic.document_id == document_id)
        .order_by(Topic.id)
    )

    topics = db.scalars(statement).all()

    return {
        "success": True,
        "message": "Topics retrieved successfully.",
        "data": [
            serialize_topic(topic)
            for topic in topics
        ],
    }
