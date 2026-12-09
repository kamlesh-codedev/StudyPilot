from __future__ import annotations

import os

from dotenv import load_dotenv
from sqlalchemy.exc import ArgumentError
from sqlalchemy.engine import URL, make_url

load_dotenv()


def get_database_url() -> URL:
    """Return the configured PostgreSQL URL using the psycopg 3 driver."""
    raw_url = os.environ.get("DATABASE_URL", "").strip()
    if not raw_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Configure it before starting the application "
            "or running Alembic."
        )

    try:
        url = make_url(raw_url)
    except ArgumentError as exc:
        raise ValueError("DATABASE_URL is not a valid SQLAlchemy URL.") from exc

    if url.drivername in {"postgres", "postgresql"}:
        return url.set(drivername="postgresql+psycopg")
    if url.drivername == "postgresql+psycopg":
        return url

    raise ValueError(
        "DATABASE_URL must use PostgreSQL with the psycopg 3 driver "
        "(postgresql:// or postgresql+psycopg://)."
    )


def get_psycopg_dsn() -> str:
    """Return a psycopg-compatible DSN for the existing raw-SQL vector store."""
    return get_database_url().set(drivername="postgresql").render_as_string(
        hide_password=False
    )