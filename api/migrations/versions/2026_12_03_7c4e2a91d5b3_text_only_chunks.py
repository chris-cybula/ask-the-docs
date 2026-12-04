# Migration 7c4e2a91d5b3
# Text-only chunks: chunks.embedding may be empty, so python -m ingest.embed --text-only can load the docs for keyword
# search without any Voyage call (the free CI eval). Going back deletes the text-only chunks first, since the column
# can't be required again while they are there.

from typing import Sequence, Union

from alembic import op
import pgvector.sqlalchemy

revision: str = "7c4e2a91d5b3"
down_revision: Union[str, Sequence[str], None] = "0aca8854b12d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        "chunks",
        "embedding",
        existing_type=pgvector.sqlalchemy.Vector(dim=1024),
        nullable=True,
    )


def downgrade() -> None:
    op.execute("DELETE FROM chunks WHERE embedding IS NULL")
    op.alter_column(
        "chunks",
        "embedding",
        existing_type=pgvector.sqlalchemy.Vector(dim=1024),
        nullable=False,
    )
