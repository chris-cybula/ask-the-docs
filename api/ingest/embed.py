# Docs embedder
# Reads chunks.json, compares it with the chunks table by id, hash and model, sends only new or changed chunks to Voyage AI
# (input_type "document", small batches paced to the account's rate limits) and saves each batch in its own transaction,
# so a stopped run keeps what it finished. Deletes chunks that are gone. Stops before any call when the worst case would pass the
# Voyage token budget. --dry-run shows the plan and the budget without calling the API.
# For eval experiments, --chunks reads another chunks file, --model embeds with another Voyage model, and --schema saves into
# an experiment schema's own chunks table (created as a copy of the app's, with the same indexes), so the app's chunks and
# search are never touched. Voyage calls are still counted in the one shared budget table.
# --text-only saves the chunks' text without vectors and with the model "none", so keyword search works with no Voyage
# key or call at all (the CI evals load the docs this way); it refuses a table that already holds embedded chunks, so
# real vectors are never wiped, and a later run without it embeds every text-only chunk.

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
from sqlalchemy import ColumnElement, delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.config import get_settings
from app.db import check_schema, connect_args
from app.tables import StoredChunk
from app.voyage import (
    EMBEDDING_MODEL,
    EMBEDDING_MODELS,
    Pacer,
    VoyageClient,
    VoyageError,
    tokens_used,
    worst_case_tokens,
)
from ingest.chunk import CHUNKS_FILE, Chunk, ChunkedDocs
from ingest.download import DOCS_DIR

BATCH_CHUNKS = 128

BATCH_TOKENS = 3_000

TEXT_ONLY_MODEL = "none"

Progress = Callable[[int, int, int], None]


class EmbedError(Exception):
    pass


@dataclass
class EmbedPlan:
    to_embed: list[Chunk]

    to_delete: list[str]

    unchanged: int

    @property
    def tokens(self) -> int:
        return sum(chunk.tokens for chunk in self.to_embed)

    @property
    def worst_case(self) -> int:
        return worst_case_tokens([chunk.text for chunk in self.to_embed])


@dataclass
class EmbedResult:
    embedded: int

    deleted: int

    unchanged: int

    tokens: int


def load_chunks(docs_dir: Path, name: str = CHUNKS_FILE) -> ChunkedDocs:
    chunks_file = docs_dir / name
    if not chunks_file.is_file():
        raise EmbedError(f"No {name} in {docs_dir}. Run: python -m ingest.chunk")
    try:
        return ChunkedDocs.model_validate_json(chunks_file.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise EmbedError(
            f"{name} doesn't match the chunker's format. Run: python -m ingest.chunk ({error})"
        ) from error


async def plan_embedding(
    session: AsyncSession, chunks: list[Chunk], model: str = EMBEDDING_MODEL
) -> EmbedPlan:
    rows = await session.execute(select(StoredChunk.id, StoredChunk.hash, StoredChunk.model))
    stored = {chunk_id: (chunk_hash, stored_model) for chunk_id, chunk_hash, stored_model in rows}
    to_embed = [chunk for chunk in chunks if stored.get(chunk.id) != (chunk.hash, model)]
    wanted = {chunk.id for chunk in chunks}
    to_delete = sorted(chunk_id for chunk_id in stored if chunk_id not in wanted)
    return EmbedPlan(to_embed=to_embed, to_delete=to_delete, unchanged=len(chunks) - len(to_embed))


def batches(chunks: list[Chunk], max_chunks: int, max_tokens: int) -> list[list[Chunk]]:
    groups: list[list[Chunk]] = []
    current: list[Chunk] = []
    tokens = 0
    for chunk in chunks:
        if current and (len(current) >= max_chunks or tokens + chunk.tokens > max_tokens):
            groups.append(current)
            current, tokens = [], 0
        current.append(chunk)
        tokens += chunk.tokens
    if current:
        groups.append(current)
    return groups


async def save_batch(
    session: AsyncSession,
    chunks: list[Chunk],
    vectors: Sequence[list[float] | None],
    model: str = EMBEDDING_MODEL,
) -> None:
    rows = [
        {
            "id": chunk.id,
            "url": chunk.url,
            "title": chunk.title,
            "trail": chunk.trail,
            "text": chunk.text,
            "tokens": chunk.tokens,
            "hash": chunk.hash,
            "model": model,
            "embedding": vector,
        }
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    statement = insert(StoredChunk).values(rows)
    columns = ("url", "title", "trail", "text", "tokens", "hash", "model", "embedding")
    updates: dict[str, ColumnElement[Any]] = {
        column: statement.excluded[column] for column in columns
    }
    updates["embedded_at"] = func.now()
    await session.execute(statement.on_conflict_do_update(index_elements=["id"], set_=updates))


async def run_embedding(
    sessions: async_sessionmaker[AsyncSession],
    voyage: VoyageClient,
    plan: EmbedPlan,
    *,
    batch_tokens: int = BATCH_TOKENS,
    progress: Progress | None = None,
) -> EmbedResult:
    await voyage.check_budget(plan.worst_case)
    if plan.to_delete:
        async with sessions.begin() as session:
            await session.execute(delete(StoredChunk).where(StoredChunk.id.in_(plan.to_delete)))
    groups = batches(plan.to_embed, BATCH_CHUNKS, batch_tokens)
    used = 0
    for number, group in enumerate(groups, start=1):
        result = await voyage.embed([chunk.text for chunk in group], "document", "embed-docs")
        async with sessions.begin() as session:
            await save_batch(session, group, result.vectors, voyage.embedding_model)
        used += result.tokens
        if progress:
            progress(number, len(groups), result.tokens)
    return EmbedResult(
        embedded=len(plan.to_embed),
        deleted=len(plan.to_delete),
        unchanged=plan.unchanged,
        tokens=used,
    )


async def embedded_models(session: AsyncSession) -> set[str]:
    rows = await session.scalars(
        select(StoredChunk.model).where(StoredChunk.model != TEXT_ONLY_MODEL).distinct()
    )
    return set(rows)


async def store_text_only(
    sessions: async_sessionmaker[AsyncSession], plan: EmbedPlan
) -> EmbedResult:
    async with sessions.begin() as session:
        if plan.to_delete:
            await session.execute(delete(StoredChunk).where(StoredChunk.id.in_(plan.to_delete)))
        for start in range(0, len(plan.to_embed), BATCH_CHUNKS):
            group = plan.to_embed[start : start + BATCH_CHUNKS]
            await save_batch(session, group, [None] * len(group), TEXT_ONLY_MODEL)
    return EmbedResult(
        embedded=len(plan.to_embed),
        deleted=len(plan.to_delete),
        unchanged=plan.unchanged,
        tokens=0,
    )


async def load_text_only(
    sessions: async_sessionmaker[AsyncSession],
    chunks: list[Chunk],
    dry_run: bool,
    table: str,
) -> int:
    async with sessions() as session:
        embedded = await embedded_models(session)
        plan = await plan_embedding(session, chunks, TEXT_ONLY_MODEL)
    if embedded:
        raise EmbedError(
            f"{table} already holds chunks embedded with {', '.join(sorted(embedded))}; "
            "--text-only only loads a database without vectors, so they stay as they are."
        )
    print(
        f"{len(plan.to_embed)} chunks to save as text only, {len(plan.to_delete)} to delete, "
        f"{plan.unchanged} unchanged. No Voyage calls, table {table}."
    )
    if dry_run:
        print("Dry run: nothing was saved.")
        return 0
    result = await store_text_only(sessions, plan)
    print(
        f"Saved {result.embedded} as text only, deleted {result.deleted}, "
        f"kept {result.unchanged} unchanged."
    )
    return 0


def minutes_needed(
    tokens: int, groups: int, requests_per_minute: int, tokens_per_minute: int
) -> int:
    return math.ceil(max(groups / requests_per_minute, tokens / tokens_per_minute))


def progress_printer() -> Progress:
    started = time.monotonic()

    def show(number: int, total: int, tokens: int) -> None:
        per_batch = (time.monotonic() - started) / number
        left = math.ceil(per_batch * (total - number) / 60)
        print(
            f"Batch {number}/{total} saved ({tokens:,} tokens). About {left} min left.", flush=True
        )

    return show


async def create_experiment_table(sessions: async_sessionmaker[AsyncSession], schema: str) -> None:
    async with sessions.begin() as session:
        await session.execute(text(f"CREATE SCHEMA IF NOT EXISTS {check_schema(schema)}"))
        await session.execute(
            text(f"CREATE TABLE IF NOT EXISTS {schema}.chunks (LIKE public.chunks INCLUDING ALL)")
        )


async def embed_docs(
    dry_run: bool,
    batch_tokens: int,
    chunks_name: str = CHUNKS_FILE,
    model: str = EMBEDDING_MODEL,
    schema: str | None = None,
    text_only: bool = False,
) -> int:
    settings = get_settings()
    docs = load_chunks(DOCS_DIR, chunks_name)
    api_key = settings.voyage_api_key.get_secret_value() if settings.voyage_api_key else ""
    if not dry_run and not text_only and not api_key:
        raise EmbedError("VOYAGE_API_KEY isn't set. Add it to api/.env (see .env.example).")
    engine = create_async_engine(
        settings.database_url, poolclass=NullPool, connect_args=connect_args(schema)
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        if schema is not None:
            await create_experiment_table(sessions, schema)
        if text_only:
            return await load_text_only(
                sessions, docs.chunks, dry_run, f"{schema or 'public'}.chunks"
            )
        async with sessions() as session:
            plan = await plan_embedding(session, docs.chunks, model)
            used = await tokens_used(session)
        groups = len(batches(plan.to_embed, BATCH_CHUNKS, batch_tokens))
        print(
            f"{len(plan.to_embed)} chunks to embed (about {plan.tokens:,} tokens in {groups} batches), "
            f"{len(plan.to_delete)} to delete, {plan.unchanged} unchanged. Model {model}, "
            f"table {schema or 'public'}.chunks."
        )
        print(
            f"Voyage budget: {used:,} of {settings.voyage_token_budget:,} tokens counted so far; "
            f"this run reserves at most {plan.worst_case:,}."
        )
        minutes = minutes_needed(
            plan.tokens,
            groups,
            settings.voyage_requests_per_minute,
            settings.voyage_tokens_per_minute,
        )
        print(
            f"Rate limits: {settings.voyage_requests_per_minute} requests and "
            f"{settings.voyage_tokens_per_minute:,} tokens a minute, so about {minutes} min. "
            "Stop any time: the next run carries on."
        )
        if dry_run:
            print("Dry run: nothing was sent or saved.")
            return 0
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            pacer = Pacer(settings.voyage_requests_per_minute, settings.voyage_tokens_per_minute)
            voyage = VoyageClient(
                client,
                api_key,
                sessions,
                settings.voyage_token_budget,
                pacer=pacer,
                embedding_model=model,
            )
            result = await run_embedding(
                sessions, voyage, plan, batch_tokens=batch_tokens, progress=progress_printer()
            )
        print(
            f"Embedded {result.embedded}, deleted {result.deleted}, kept {result.unchanged} unchanged. "
            f"Voyage counted {result.tokens:,} tokens."
        )
        return 0
    except OperationalError as error:
        raise EmbedError(
            f"Can't reach Postgres. Start it: docker compose up -d --wait db ({error.orig})"
        ) from error
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embed new or changed chunks with Voyage AI.")
    parser.add_argument(
        "--dry-run", action="store_true", help="show what would be sent, without calling the API"
    )
    parser.add_argument(
        "--batch-tokens",
        type=int,
        default=BATCH_TOKENS,
        help=f"most tokens per request (default {BATCH_TOKENS:,})",
    )
    parser.add_argument(
        "--chunks",
        default=CHUNKS_FILE,
        help=f"chunks file in the docs folder (default {CHUNKS_FILE})",
    )
    parser.add_argument(
        "--model",
        choices=EMBEDDING_MODELS,
        default=EMBEDDING_MODEL,
        help=f"Voyage embedding model (default {EMBEDDING_MODEL})",
    )
    parser.add_argument("--schema", help="experiment schema to save into, e.g. exp_chunks_250")
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="save the chunks for keyword search without vectors (no Voyage key or call)",
    )
    args = parser.parse_args(argv)
    if args.text_only and args.model != EMBEDDING_MODEL:
        print(
            "Embed stopped: --text-only saves no vectors, so it takes no --model.", file=sys.stderr
        )
        return 1
    if (args.chunks != CHUNKS_FILE or args.model != EMBEDDING_MODEL) and args.schema is None:
        print(
            "Embed stopped: another chunks file or model needs --schema, so the app's chunks stay as they are.",
            file=sys.stderr,
        )
        return 1

    try:
        return asyncio.run(
            embed_docs(
                args.dry_run,
                args.batch_tokens,
                args.chunks,
                args.model,
                args.schema,
                args.text_only,
            )
        )
    except (EmbedError, VoyageError, ValueError) as error:
        print(f"Embed stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
