"""Persist topic/question source references and answer feedback.

Revision ID: 0002_workflow_source_and_answer_data
Revises: 0001_initial_schema
"""

from typing import Sequence, Union

from alembic import op
from sqlalchemy.dialects import postgresql
import sqlalchemy as sa

revision: str = "0002_workflow_s_data"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "topics",
        sa.Column(
            "source_chunk_indices",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "questions",
        sa.Column(
            "source_chunk_indices",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column("questions", sa.Column("correct_answer", sa.Text(), nullable=True))
    op.add_column("answers", sa.Column("score", sa.Numeric(5, 4), nullable=True))
    op.add_column("answers", sa.Column("feedback", sa.Text(), nullable=True))
    op.create_check_constraint(
        op.f("ck_answers_score_between_zero_and_one"),
        "answers",
        "score IS NULL OR (score >= 0 AND score <= 1)",
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_answers_score_between_zero_and_one"),
        "answers",
        type_="check",
    )
    op.drop_column("answers", "feedback")
    op.drop_column("answers", "score")
    op.drop_column("questions", "correct_answer")
    op.drop_column("questions", "source_chunk_indices")
    op.drop_column("topics", "source_chunk_indices")
