# Migration ed065f338a1c
# langfuse_usage: one row per Langfuse billing period (keyed by its start date) with the Langfuse units reserved so far,
# which the tracing cap (below Langfuse's free 50,000 units a month) is counted from.

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "ed065f338a1c"
down_revision: Union[str, Sequence[str], None] = "a9ba0750d13e"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "langfuse_usage",
        sa.Column("month", sa.Date(), nullable=False),
        sa.Column("units", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("month"),
    )


def downgrade() -> None:
    op.drop_table("langfuse_usage")
