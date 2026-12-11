from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
import hmac
import hashlib
from types import SimpleNamespace

import pytest
from fastapi import UploadFile
from fastapi import BackgroundTasks
from datetime import datetime, timezone

from app.api.v1 import quizzes as quiz_api
from app.api.v1 import documents as document_api
from app.core.security import TokenValidationError, decode_hs256_token
from app.models.answer import Answer
from app.models.attempt import QuizAttempt
from app.models.question import Question
from app.models.quiz import Quiz
from app.services.document_service.storage import (
    PDFUploadTooLargeError,
    store_pdf_upload,
)
from app.services.llm.llm_client import create_gemini_json_caller
from app.services.quiz_service.persistence import (
    evaluator_question,
    generated_question_values,
    resolve_submitted_option,
)
from app.services.quiz_service.quiz_generator import (
    QuizGenerationError,
    QuizGenerator,
)


def _b64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _jwt(secret: str, claims: dict, algorithm: str = "HS256") -> str:
    header = _b64url(
        json.dumps({"alg": algorithm, "typ": "JWT"}).encode("utf-8")
    )
    payload = _b64url(json.dumps(claims).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    signature = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url(signature)}"


def test_hs256_access_token_requires_valid_signature_and_expiry() -> None:
    secret = "a-secure-test-secret-with-at-least-32-bytes"
    token = _jwt(secret, {"sub": "student@example.com", "exp": 200})

    claims = decode_hs256_token(token, secret, now=100)

    assert claims["sub"] == "student@example.com"
    with pytest.raises(TokenValidationError, match="expired"):
        decode_hs256_token(token, secret, now=200)

    with pytest.raises(TokenValidationError, match="HS256"):
        decode_hs256_token(
            _jwt(secret, {"sub": "student@example.com", "exp": 200}, "none"),
            secret,
            now=100,
        )

    tampered = token.rsplit(".", 1)[0] + "." + _b64url(b"invalid")
    with pytest.raises(TokenValidationError, match="signature"):
        decode_hs256_token(tampered, secret, now=100)

    huge_expiration = _jwt(
        secret,
        {"sub": "student@example.com", "exp": 10**1000},
    )
    with pytest.raises(TokenValidationError, match="numeric exp"):
        decode_hs256_token(huge_expiration, secret, now=100)


def test_llm_caller_requires_an_explicit_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        create_gemini_json_caller()


def test_upload_storage_enforces_size_limit_and_removes_partial_file(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DOCUMENT_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_PDF_UPLOAD_BYTES", "10")

    upload = UploadFile(
        filename="notes.pdf",
        file=BytesIO(b"%PDF-12345"),
    )
    storage_key, path, size = asyncio.run(store_pdf_upload(upload))
    assert storage_key.endswith(".pdf")
    assert path.read_bytes() == b"%PDF-12345"
    assert size == 10

    oversized_upload = UploadFile(
        filename="large.pdf",
        file=BytesIO(b"%PDF-123456"),
    )
    with pytest.raises(PDFUploadTooLargeError):
        asyncio.run(store_pdf_upload(oversized_upload))
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_upload_endpoint_persists_document_and_schedules_processing(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("DOCUMENT_STORAGE_DIR", str(tmp_path))

    class FakeDB:
        def __init__(self) -> None:
            self.document = None

        def add(self, document) -> None:
            self.document = document
            document.id = 8

        def commit(self) -> None:
            return None

        def refresh(self, _document) -> None:
            return None

        def rollback(self) -> None:
            return None

    fake_db = FakeDB()
    background_tasks = BackgroundTasks()
    response = asyncio.run(
        document_api.upload_document(
            background_tasks=background_tasks,
            file=UploadFile(
                filename=r"C:\uploads\notes.pdf",
                file=BytesIO(b"%PDF-actual test bytes"),
            ),
            current_user=SimpleNamespace(id=4),
            db=fake_db,
        )
    )

    assert response["data"]["document_id"] == 8
    assert response["data"]["filename"] == "notes.pdf"
    assert response["data"]["status"] == "pending"
    assert fake_db.document.owner_id == 4
    assert len(background_tasks.tasks) == 1
    assert len(list(tmp_path.glob("*.pdf"))) == 1


def test_generated_multiple_choice_persists_safe_option_keys() -> None:
    values = generated_question_values(
        {
            "question_type": "mcq",
            "question": "Which option is correct?",
            "options": ["First", "Second", "Third", "Fourth"],
            "correct_answer": "Third",
            "explanation": "The source says the third option.",
            "source_chunk_indices": [2],
        }
    )

    assert values["question_type"] == "multiple_choice"
    assert values["correct_option"] == "C"
    assert values["correct_answer"] == "Third"
    stored_question = SimpleNamespace(
        id=11,
        question_type=values["question_type"],
        prompt=values["prompt"],
        options=values["options"],
        correct_option=values["correct_option"],
        correct_answer=values["correct_answer"],
        explanation=values["explanation"],
        source_chunk_indices=values["source_chunk_indices"],
    )
    adapted = evaluator_question(stored_question)

    assert adapted["question_type"] == "mcq"
    assert adapted["correct_answer"] == "Third"
    assert resolve_submitted_option(stored_question, "C") == "Third"
    with pytest.raises(ValueError, match="available option"):
        resolve_submitted_option(stored_question, "E")


def test_quiz_generator_applies_requested_difficulty() -> None:
    prompts: list[str] = []

    def fake_llm(_system_prompt: str, user_prompt: str) -> dict:
        prompts.append(user_prompt)
        return {
            "questions": [
                {
                    "question_type": "mcq",
                    "question": "Which fact is in the notes?",
                    "options": ["One", "Two", "Three", "Four"],
                    "correct_answer": "One",
                    "explanation": "The notes state this fact.",
                    "source_chunk_indices": [0],
                }
            ]
        }

    result = QuizGenerator(llm_caller=fake_llm).generate(
        document_id=5,
        topic={"topic_id": 3, "name": "Topic"},
        chunks=[
            {
                "document_id": 5,
                "chunk_index": 0,
                "content": "The notes state the first fact.",
            }
        ],
        num_questions=1,
        question_types=["mcq"],
        difficulty="hard",
    )

    assert result["question_count"] == 1
    assert "Difficulty: hard" in prompts[0]
    with pytest.raises(QuizGenerationError, match="difficulty"):
        QuizGenerator(llm_caller=fake_llm).generate(
            document_id=5,
            topic="Topic",
            chunks=[
                {
                    "document_id": 5,
                    "chunk_index": 0,
                    "content": "The notes state the first fact.",
                }
            ],
            num_questions=1,
            difficulty="extreme",
        )


def test_submission_scores_and_persists_unanswered_questions(monkeypatch) -> None:
    choice_question = Question(
        id=31,
        position=1,
        question_type="multiple_choice",
        prompt="Which option is correct?",
        options=[
            {"key": "A", "text": "First"},
            {"key": "B", "text": "Second"},
            {"key": "C", "text": "Third"},
            {"key": "D", "text": "Fourth"},
        ],
        correct_option="C",
        correct_answer="Third",
        explanation="The cited notes support the third option.",
        source_chunk_indices=[2],
    )
    short_question = Question(
        id=32,
        position=2,
        question_type="short_answer",
        prompt="Describe the concept.",
        options=[],
        correct_answer="A detailed response.",
        explanation="The cited notes explain the concept.",
        source_chunk_indices=[2],
    )
    quiz = Quiz(
        id=7,
        topic_id=4,
        difficulty="medium",
        questions=[choice_question, short_question],
    )
    evidence = SimpleNamespace(
        document_id=5,
        chunk_index=2,
        section_title="Concepts",
        content="The concept is described in the notes.",
    )

    class FakeDB:
        def __init__(self) -> None:
            self.added = []

        def get(self, _model, _record_id):
            return SimpleNamespace(document_id=5)

        def scalars(self, _statement):
            return SimpleNamespace(all=lambda: [evidence])

        def add(self, item) -> None:
            self.added.append(item)
            if isinstance(item, QuizAttempt):
                item.id = 19

        def flush(self) -> None:
            return None

        def commit(self) -> None:
            return None

        def refresh(self, _item) -> None:
            return None

    fake_db = FakeDB()
    monkeypatch.setattr(quiz_api, "get_owned_quiz", lambda **_kwargs: quiz)

    response = quiz_api.submit_quiz(
        quiz_id=7,
        payload={"answers": [{"question_id": 31, "selected_option": "C"}]},
        current_user=SimpleNamespace(id=3),
        db=fake_db,
    )

    saved_attempt = next(
        item for item in fake_db.added if isinstance(item, QuizAttempt)
    )
    saved_answers = [item for item in fake_db.added if isinstance(item, Answer)]
    assert response["data"]["attempt_id"] == 19
    assert response["data"]["score"] == 50.0
    assert saved_attempt.status == "submitted"
    assert len(saved_answers) == 2
    unanswered = next(answer for answer in saved_answers if answer.question_id == 32)
    assert unanswered.selected_option is None
    assert unanswered.response_text is None
    assert unanswered.score == 0


def test_start_attempt_persists_in_progress_state(monkeypatch) -> None:
    quiz = Quiz(
        id=7,
        topic_id=4,
        questions=[
            Question(
                id=31,
                position=1,
                question_type="multiple_choice",
                prompt="Question",
                options=[{"key": "A", "text": "Answer"}],
                correct_option="A",
                correct_answer="Answer",
                source_chunk_indices=[2],
            )
        ],
    )

    class FakeDB:
        def __init__(self) -> None:
            self.attempt = None

        def add(self, attempt) -> None:
            self.attempt = attempt
            attempt.id = 19

        def commit(self) -> None:
            return None

        def refresh(self, _item) -> None:
            return None

    fake_db = FakeDB()
    monkeypatch.setattr(quiz_api, "get_owned_quiz", lambda **_kwargs: quiz)
    response = quiz_api.start_quiz_attempt(
        quiz_id=7,
        current_user=SimpleNamespace(id=3),
        db=fake_db,
    )

    assert response["data"]["attempt_id"] == 19
    assert response["data"]["status"] == "in_progress"
    assert fake_db.attempt.started_at is not None
    assert fake_db.attempt.submitted_at is None


def test_submit_finishes_owned_attempt_without_resetting_start_time(monkeypatch) -> None:
    question = Question(
        id=31,
        position=1,
        question_type="multiple_choice",
        prompt="Which option is correct?",
        options=[{"key": "A", "text": "Correct"}],
        correct_option="A",
        correct_answer="Correct",
        explanation="The source supports this.",
        source_chunk_indices=[2],
    )
    quiz = Quiz(id=7, topic_id=4, questions=[question])
    start_time = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)
    attempt = QuizAttempt(
        id=19,
        quiz_id=7,
        user_id=3,
        status="in_progress",
        started_at=start_time,
    )
    evidence = SimpleNamespace(
        document_id=5,
        chunk_index=2,
        section_title="Concepts",
        content="The source supports the correct option.",
    )

    class FakeDB:
        def __init__(self) -> None:
            self.answers = []

        def scalar(self, _statement):
            return attempt

        def get(self, _model, _record_id):
            return SimpleNamespace(document_id=5)

        def scalars(self, _statement):
            return SimpleNamespace(all=lambda: [evidence])

        def add(self, item) -> None:
            if isinstance(item, Answer):
                self.answers.append(item)

        def flush(self) -> None:
            return None

        def commit(self) -> None:
            return None

        def refresh(self, _item) -> None:
            return None

    fake_db = FakeDB()
    monkeypatch.setattr(quiz_api, "get_owned_quiz", lambda **_kwargs: quiz)
    response = quiz_api.submit_quiz(
        quiz_id=7,
        payload={
            "attempt_id": 19,
            "answers": [{"question_id": 31, "selected_option": "A"}],
        },
        current_user=SimpleNamespace(id=3),
        db=fake_db,
    )

    assert response["data"]["attempt_id"] == 19
    assert attempt.status == "submitted"
    assert attempt.started_at == start_time
    assert attempt.submitted_at is not None
    assert fake_db.answers[0].is_correct is True


def test_quiz_student_serialization_does_not_expose_answer_keys() -> None:
    question = Question(
        id=31,
        position=1,
        question_type="multiple_choice",
        prompt="Which option is correct?",
        options=[{"key": "A", "text": "First"}],
        correct_option="A",
        correct_answer="First",
        explanation="Private explanation.",
    )
    quiz = Quiz(
        id=7,
        topic_id=4,
        questions=[question],
    )

    serialized = quiz_api.serialize_quiz_for_student(quiz)

    assert "correct_answer" not in serialized["questions"][0]
    assert "correct_option" not in serialized["questions"][0]
    assert "explanation" not in serialized["questions"][0]


def test_generate_endpoint_stores_only_source_validated_questions(monkeypatch) -> None:
    document = SimpleNamespace(id=5, owner_id=3, status="ready")
    topic = SimpleNamespace(
        id=4,
        document_id=5,
        name="Concepts",
        description="Important concepts",
        source_chunk_indices=[2],
    )
    evidence = SimpleNamespace(
        document_id=5,
        chunk_index=2,
        section_title="Concepts",
        content="The notes explain the correct option.",
    )

    class FakeDB:
        def __init__(self) -> None:
            self.scalar_calls = 0
            self.scalars_calls = 0
            self.quiz = None

        def scalar(self, _statement):
            self.scalar_calls += 1
            return document if self.scalar_calls == 1 else topic

        def scalars(self, _statement):
            self.scalars_calls += 1
            rows = [evidence] if self.scalars_calls == 1 else []
            return SimpleNamespace(all=lambda: rows)

        def add(self, quiz) -> None:
            self.quiz = quiz
            quiz.id = 12
            quiz.created_at = datetime.now(timezone.utc)
            for index, question in enumerate(quiz.questions, start=30):
                question.id = index

        def commit(self) -> None:
            return None

        def refresh(self, _quiz) -> None:
            return None

    class FakeGenerator:
        def __init__(self, *, llm_caller) -> None:
            assert llm_caller is not None

        def generate(self, **_kwargs):
            return {
                "questions": [
                    {
                        "question_id": "Q1",
                        "question_type": "mcq",
                        "question": "Which option is supported?",
                        "options": ["Supported", "No", "Maybe", "Unknown"],
                        "correct_answer": "Supported",
                        "explanation": "The notes state this.",
                        "source_chunk_indices": [2],
                    }
                ]
            }

    class FakeEvaluator:
        def __init__(self, *, llm_caller) -> None:
            assert llm_caller is not None

        def validate_quiz(self, **_kwargs):
            return {
                "results": [
                    {"question_id": "Q1", "is_valid": True},
                ]
            }

    fake_db = FakeDB()
    monkeypatch.setattr(quiz_api, "create_gemini_json_caller", lambda: object())
    monkeypatch.setattr(quiz_api, "QuizGenerator", FakeGenerator)
    monkeypatch.setattr(quiz_api, "QuizEvaluator", FakeEvaluator)

    response = quiz_api.generate_quiz(
        payload={
            "document_id": 5,
            "topic_id": 4,
            "difficulty": "hard",
            "question_count": 1,
        },
        current_user=SimpleNamespace(id=3),
        db=fake_db,
    )

    saved_question = fake_db.quiz.questions[0]
    assert response["data"]["quiz_id"] == 12
    assert saved_question.question_type == "multiple_choice"
    assert saved_question.correct_option == "A"
    assert saved_question.correct_answer == "Supported"
    assert saved_question.source_chunk_indices == [2]
    assert saved_question.grounding_validation_passed is True
    assert "correct_answer" not in response["data"]["questions"][0]


def test_generate_endpoint_adapts_to_attempt_history_and_reuses_missed_question(
    monkeypatch,
) -> None:
    document = SimpleNamespace(id=5, owner_id=3, status="ready")
    topic = SimpleNamespace(
        id=4,
        document_id=5,
        name="Database Systems",
        description="Database concepts",
        source_chunk_indices=[0, 1],
    )
    evidence = [
        SimpleNamespace(
            document_id=5,
            chunk_index=0,
            section_title="Normalization",
            content="Normalization reduces redundant data.",
        ),
        SimpleNamespace(
            document_id=5,
            chunk_index=1,
            section_title="Indexing",
            content="Indexes support faster lookup.",
        ),
    ]
    previous_question = Question(
        id=20,
        position=1,
        question_type="multiple_choice",
        prompt="What does normalization reduce?",
        options=[
            {"key": "A", "text": "Redundancy"},
            {"key": "B", "text": "Availability"},
            {"key": "C", "text": "Index size"},
            {"key": "D", "text": "Query syntax"},
        ],
        correct_option="A",
        correct_answer="Redundancy",
        explanation="The source describes reducing redundant data.",
        source_chunk_indices=[0],
        grounding_validation_passed=True,
    )
    previous_question.id = 20
    previous_question.quiz_id = 9
    previous_quiz_question = Question(
        id=21,
        quiz_id=9,
        position=2,
        question_type="multiple_choice",
        prompt="What does an index support?",
        options=[
            {"key": "A", "text": "Faster lookup"},
            {"key": "B", "text": "Normalization"},
            {"key": "C", "text": "Redundancy"},
            {"key": "D", "text": "Transactions"},
        ],
        correct_option="A",
        correct_answer="Faster lookup",
        explanation="The source describes faster lookup.",
        source_chunk_indices=[1],
        grounding_validation_passed=True,
    )
    old_attempt = SimpleNamespace(
        id=30,
        submitted_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
    )
    incorrect_answer = SimpleNamespace(is_correct=False)

    class FakeDB:
        def __init__(self) -> None:
            self.scalar_calls = 0
            self.scalars_calls = 0
            self.quiz = None

        def scalar(self, _statement):
            self.scalar_calls += 1
            return document if self.scalar_calls == 1 else topic

        def scalars(self, _statement):
            self.scalars_calls += 1
            rows = (
                evidence
                if self.scalars_calls == 1
                else [previous_question, previous_quiz_question]
            )
            return SimpleNamespace(all=lambda: rows)

        def execute(self, _statement):
            assert "quiz_attempts.user_id" in str(_statement)
            return SimpleNamespace(
                all=lambda: [(old_attempt, previous_question, incorrect_answer)]
            )

        def add(self, quiz) -> None:
            self.quiz = quiz
            quiz.id = 12
            quiz.created_at = datetime.now(timezone.utc)
            for index, question in enumerate(quiz.questions, start=30):
                question.id = index

        def commit(self) -> None:
            return None

        def refresh(self, _quiz) -> None:
            return None

    class FakeGenerator:
        requested: list[tuple[int, int]] = []

        def __init__(self, *, llm_caller) -> None:
            assert llm_caller is not None

        def generate(self, *, document_id, chunks, num_questions, **_kwargs):
            chunk_index = chunks[0]["chunk_index"]
            self.requested.append((chunk_index, num_questions))
            return {
                "questions": [
                    {
                        "question_id": f"Q{index}",
                        "question_type": "mcq",
                        "question": (
                            f"New question {index} about chunk {chunk_index}?"
                        ),
                        "options": ["Correct", "Wrong 1", "Wrong 2", "Wrong 3"],
                        "correct_answer": "Correct",
                        "explanation": "Supported by the cited study material.",
                        "source_chunk_indices": [chunk_index],
                    }
                    for index in range(1, num_questions + 1)
                ]
            }

    class FakeEvaluator:
        received_questions = []
        received_evidence = []

        def __init__(self, *, llm_caller) -> None:
            assert llm_caller is not None

        def validate_quiz(self, *, questions, evidence_chunks, **_kwargs):
            type(self).received_questions = questions
            type(self).received_evidence = evidence_chunks
            available_indices = {
                chunk["chunk_index"] for chunk in evidence_chunks
            }
            return {
                "results": [
                    {
                        "question_id": question["question_id"],
                        "is_valid": bool(question["source_chunk_indices"])
                        and set(question["source_chunk_indices"]).issubset(
                            available_indices
                        ),
                    }
                    for question in questions
                ]
            }

    FakeGenerator.requested = []
    FakeEvaluator.received_questions = []
    FakeEvaluator.received_evidence = []
    fake_db = FakeDB()
    monkeypatch.setattr(quiz_api, "create_gemini_json_caller", lambda: object())
    monkeypatch.setattr(quiz_api, "QuizGenerator", FakeGenerator)
    monkeypatch.setattr(quiz_api, "QuizEvaluator", FakeEvaluator)

    response = quiz_api.generate_quiz(
        payload={
            "document_id": 5,
            "topic_id": 4,
            "question_count": 4,
        },
        current_user=SimpleNamespace(id=3),
        db=fake_db,
    )

    saved_quiz = fake_db.quiz
    assert response["data"]["quiz_id"] == 12
    assert saved_quiz.quiz_type == "adaptive"
    assert len(saved_quiz.questions) == 4
    assert sum(count for _, count in FakeGenerator.requested) == 3
    assert any(question.prompt == previous_question.prompt for question in saved_quiz.questions)
    assert all(question.grounding_validation_passed for question in saved_quiz.questions)
    assert all(
        set(question.source_chunk_indices).issubset({0, 1})
        for question in saved_quiz.questions
    )
    assert len({question.prompt for question in saved_quiz.questions}) == 4
    assert {
        chunk["chunk_index"] for chunk in FakeEvaluator.received_evidence
    } == {0, 1}


def test_quiz_proof_returns_grounding_and_source_without_answer_keys(
    monkeypatch,
) -> None:
    question = Question(
        id=31,
        position=1,
        question_type="multiple_choice",
        prompt="Which option is supported?",
        options=[{"key": "A", "text": "Supported"}],
        correct_option="A",
        correct_answer="Supported",
        explanation="The source says this.",
        source_chunk_indices=[2],
        grounding_validation_passed=True,
    )
    quiz = Quiz(id=12, topic_id=4, questions=[question])
    evidence = SimpleNamespace(
        document_id=5,
        chunk_index=2,
        page_number=3,
        section_title="Concepts",
        content_type="text",
        content="This excerpt supports the generated question.",
    )

    class FakeDB:
        def get(self, _model, _record_id):
            return SimpleNamespace(document_id=5)

        def scalars(self, _statement):
            return SimpleNamespace(all=lambda: [evidence])

    monkeypatch.setattr(quiz_api, "get_owned_quiz", lambda **_kwargs: quiz)
    response = quiz_api.get_quiz_proof(
        quiz_id=12,
        current_user=SimpleNamespace(id=3),
        db=FakeDB(),
    )

    proof_question = response["data"]["questions"][0]
    assert response["data"]["all_questions_validated"] is True
    assert proof_question["grounding_validation_passed"] is True
    assert proof_question["source_chunks"][0]["page_number"] == 3
    assert "correct_answer" not in proof_question
    assert "correct_option" not in proof_question
    assert "explanation" not in proof_question
