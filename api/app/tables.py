# Database tables
# The SQLAlchemy base every table model extends; the chunks table (each docs chunk with its text, link, hash and 1,024-number vector,
# searched by cosine distance through an HNSW index, plus a generated English full-text vector with the heading trail weighted A
# and the text B, searched through a GIN index); voyage_calls, the log the Voyage token budget is counted from; claude_calls,
# the log of every Claude call (model, prompt version, tokens and cost in US dollars) the monthly Claude budget is counted
# from; langfuse_usage, the Langfuse units reserved each billing period, which the tracing cap is counted from; answers,
# every question asked with its answer, the chunks sent and cited, model, prompt version, cost and time; and feedback, one
# thumbs up or down per answer with an optional comment, changeable.
# Postgres only accepts fixed-output (immutable) expressions in a generated column, and array_to_string isn't marked as one,
# so the full-text vector comes from chunk_search_vector, created before the chunks table.
# The Postgres parser keeps code names like appsettings.json or Umbraco.Cms.Core as one word, so the function first turns
# . / \ ~ @ and - into spaces (CODE_NAME_SEPARATORS); keyword search splits the question the same way, so parts match too.
# A chunk saved as text only (python -m ingest.embed --text-only, for the free CI eval) has no vector yet and the model "none",
# so keyword search finds it, vector search refuses it, and the next real embed run fills it in.
# Alembic compares these models with the database to write migrations.

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Computed,
    Connection,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Table,
    Text,
    event,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

EMBEDDING_DIMENSIONS = 1024

SEARCH_CONFIG = "english"

CODE_NAME_SEPARATORS = r"[-./\\~@]"

CREATE_SEARCH_VECTOR_FUNCTION = f"""
CREATE OR REPLACE FUNCTION chunk_search_vector(trail text[], body text)
RETURNS tsvector
LANGUAGE sql
IMMUTABLE
PARALLEL SAFE
AS $$
    SELECT setweight(
            to_tsvector('{SEARCH_CONFIG}',
                regexp_replace(array_to_string(trail, ' '), '{CODE_NAME_SEPARATORS}', ' ', 'g')),
            'A')
        || setweight(
            to_tsvector('{SEARCH_CONFIG}', regexp_replace(body, '{CODE_NAME_SEPARATORS}', ' ', 'g')),
            'B')
$$
"""


class Base(DeclarativeBase):
    pass


class StoredChunk(Base):
    __tablename__ = "chunks"

    __table_args__ = (
        Index(
            "chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("chunks_search_vector_gin", "search_vector", postgresql_using="gin"),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)

    url: Mapped[str] = mapped_column(Text)

    title: Mapped[str] = mapped_column(Text)

    trail: Mapped[list[str]] = mapped_column(ARRAY(Text))

    text: Mapped[str] = mapped_column(Text)

    tokens: Mapped[int] = mapped_column(Integer)

    hash: Mapped[str] = mapped_column(String(64))

    model: Mapped[str] = mapped_column(Text)

    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS))

    search_vector: Mapped[str] = mapped_column(
        TSVECTOR, Computed("chunk_search_vector(trail, text)", persisted=True)
    )

    embedded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


def create_search_vector_function(_table: Table, connection: Connection, **_options: Any) -> None:
    connection.execute(text(CREATE_SEARCH_VECTOR_FUNCTION))


event.listen(StoredChunk.__table__, "before_create", create_search_vector_function)


class VoyageCall(Base):
    __tablename__ = "voyage_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    purpose: Mapped[str] = mapped_column(String(50))

    model: Mapped[str] = mapped_column(String(64))

    status: Mapped[str] = mapped_column(String(20))

    texts: Mapped[int] = mapped_column(Integer)

    reserved_tokens: Mapped[int] = mapped_column(Integer)

    tokens: Mapped[int] = mapped_column(Integer)

    error: Mapped[str | None] = mapped_column(Text, default=None)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)


class ClaudeCall(Base):
    __tablename__ = "claude_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    purpose: Mapped[str] = mapped_column(String(50))

    model: Mapped[str] = mapped_column(String(64))

    prompt_version: Mapped[str] = mapped_column(String(50))

    status: Mapped[str] = mapped_column(String(20))

    reserved_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))

    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6))

    input_tokens: Mapped[int] = mapped_column(Integer, default=0)

    output_tokens: Mapped[int] = mapped_column(Integer, default=0)

    cache_write_tokens: Mapped[int] = mapped_column(Integer, default=0)

    cache_read_tokens: Mapped[int] = mapped_column(Integer, default=0)

    stop_reason: Mapped[str | None] = mapped_column(String(30), default=None)

    error: Mapped[str | None] = mapped_column(Text, default=None)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)


class LangfuseUsage(Base):
    __tablename__ = "langfuse_usage"

    month: Mapped[date] = mapped_column(Date, primary_key=True)

    units: Mapped[int] = mapped_column(Integer)


class StoredAnswer(Base):
    __tablename__ = "answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    endpoint: Mapped[str] = mapped_column(String(20))

    question: Mapped[str] = mapped_column(Text)

    answer: Mapped[str] = mapped_column(Text)

    dont_know: Mapped[str | None] = mapped_column(String(40), default=None)

    chunk_ids: Mapped[list[str]] = mapped_column(ARRAY(Text))

    cited_ids: Mapped[list[str]] = mapped_column(ARRAY(Text))

    model: Mapped[str | None] = mapped_column(String(64), default=None)

    prompt_version: Mapped[str] = mapped_column(String(50))

    input_tokens: Mapped[int | None] = mapped_column(Integer, default=None)

    output_tokens: Mapped[int | None] = mapped_column(Integer, default=None)

    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6), default=None)

    duration_ms: Mapped[float] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Feedback(Base):
    __tablename__ = "feedback"

    __table_args__ = (CheckConstraint("vote IN ('up', 'down')", name="feedback_vote_up_or_down"),)

    answer_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("answers.id", ondelete="CASCADE"), primary_key=True
    )

    vote: Mapped[str] = mapped_column(String(4))

    comment: Mapped[str | None] = mapped_column(Text, default=None)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
