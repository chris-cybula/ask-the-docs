# Migration 852e72b4dbc5
# Enable pgvector: turns on the vector extension that stores and searches embeddings.

from typing import Sequence, Union

from alembic import op


revision: str = "852e72b4dbc5"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS vector")
