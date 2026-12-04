# Migration 5e991d039bfa
# Keyword search on chunks: the chunk_search_vector function (English full-text vector, heading trail weighted A, text B,
# with . / \ ~ @ and - turned into spaces first so code names like appsettings.json also index their parts),
# a generated search_vector column filled from it for every existing and future chunk, and a GIN index on that column.

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "5e991d039bfa"
down_revision: Union[str, Sequence[str], None] = "348840dc6344"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

CREATE_SEARCH_VECTOR_FUNCTION = r"""
CREATE OR REPLACE FUNCTION chunk_search_vector(trail text[], body text)
RETURNS tsvector
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT setweight(
            to_tsvector('english', regexp_replace(array_to_string(trail, ' '), '[-./\\~@]', ' ', 'g')),
            'A')
        || setweight(
            to_tsvector('english', regexp_replace(body, '[-./\\~@]', ' ', 'g')),
            'B')
$$
"""


def upgrade() -> None:
    op.execute(CREATE_SEARCH_VECTOR_FUNCTION)
    op.add_column(
        "chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed("chunk_search_vector(trail, text)", persisted=True),
            nullable=True,
        ),
    )
    op.create_index(
        "chunks_search_vector_gin",
        "chunks",
        ["search_vector"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("chunks_search_vector_gin", table_name="chunks")
    op.drop_column("chunks", "search_vector")
    op.execute("DROP FUNCTION chunk_search_vector(text[], text)")
