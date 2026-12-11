"""Persist whether generated questions passed source-grounding validation.

Revision ID: 0003_question_grounding_validation
Revises: 0002_workflow_source_and_answer_data
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003_ground_Q_valid"
down_revision: Union[str, None] = "0002_workflow_s_data"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, None] = None


def upgrade() -> None:
    op.add_column(
        "questions",
        sa.Column(
            "grounding_validation_passed",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_column("questions", "grounding_validation_passed")
