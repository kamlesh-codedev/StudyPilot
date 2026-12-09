from __future__ import annotations

from sqlalchemy.orm import configure_mappers

from app.core.config import get_database_url, get_psycopg_dsn
from app.models import Base, DocumentChunk


def test_all_mvp_models_are_registered() -> None:
    assert set(Base.metadata.tables) == {
        "users",
        "documents",
        "document_chunks",
        "topics",
        "quizzes",
        "questions",
        "quiz_attempts",
        "answers",
    }


def test_model_relationships_are_configured() -> None:
    configure_mappers()


def test_vector_chunk_schema_matches_rag_store() -> None:
    table = DocumentChunk.__table__

    assert table.name == "document_chunks"
    assert table.c.id.type.length == 64
    document_fk = next(iter(table.c.document_id.foreign_keys))
    assert document_fk.target_fullname == "documents.id"
    assert table.c.embedding.type.dim == 768
    assert any(
        list(constraint.columns.keys()) == ["document_id", "chunk_index"]
        for constraint in table.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    )


def test_database_url_supports_sqlalchemy_and_raw_psycopg(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://quizmind_user:password@localhost:5432/quizmind",
    )

    assert get_database_url().drivername == "postgresql+psycopg"
    assert get_psycopg_dsn().startswith("postgresql://")


def test_database_url_is_required(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)

    try:
        get_database_url()
    except RuntimeError as exc:
        assert "DATABASE_URL is not set" in str(exc)
    else:
        raise AssertionError("Missing DATABASE_URL must fail explicitly.")
