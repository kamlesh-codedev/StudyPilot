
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
from app.models.topic import Topic
from app.models.quiz import Quiz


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
    Generate a quiz for a topic belonging to the user.

    Quiz generation itself is handled by the quiz service.
    """

    document_id = payload.get("document_id")
    topic_id = payload.get("topic_id")
    difficulty = payload.get("difficulty")
    question_count = payload.get("question_count")

    # Validate required fields.
    if not isinstance(document_id, int) or document_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A valid document_id is required.",
        )

    if not isinstance(topic_id, int) or topic_id <= 0:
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

    if (
        not isinstance(question_count, int)
        or isinstance(question_count, bool)
        or not 1 <= question_count <= 50
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question count must be between 1 and 50.",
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

    # Service integration contract:
    # generate_quiz(
    #     document_id, topic_id, difficulty, question_count, user_id
    # )

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Quiz generation service integration is pending.",
    )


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
    Submit answers for evaluation.

    Evaluation and attempt creation are handled by the quiz service.
    """

    quiz = get_owned_quiz(
        quiz_id=quiz_id,
        user_id=current_user.id,
        db=db,
    )

    answers = payload.get("answers")

    if not isinstance(answers, list) or not answers:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one answer is required.",
        )

    valid_question_ids = {
        question.id for question in quiz.questions
    }

    submitted_question_ids = set()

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

        if question_id in submitted_question_ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Duplicate answers for the same question are not allowed.",
            )

        submitted_question_ids.add(question_id)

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

    # Service integration contract:
    # evaluate_quiz(quiz_id, user_id, answers)
    #
    # The service is responsible for:
    # - Creating the quiz attempt.
    # - Saving submitted answers.
    # - Evaluating answers.
    # - Calculating the score.
    # - Returning the evaluation result.

    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Quiz evaluation service integration is pending.",
    )
