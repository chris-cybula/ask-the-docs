# Tests: docs embedder
# The first run embeds every chunk, a second run sends nothing, changed chunks are embedded again and removed ones deleted,
# requests use input_type "document", voyage-4 and small batches, a stopped run keeps finished batches, a run past the token
# budget stops before any request, a missing key stops early, and a dry run sends and saves nothing.
# --text-only saves the chunks without vectors and without a key or any Voyage request, keyword search finds them,
# a second run keeps them, a later real run embeds them all, and it refuses a table that already holds embedded chunks.

from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.search.keyword import keyword_search
from app.tables import EMBEDDING_DIMENSIONS, StoredChunk, VoyageCall
from app.voyage import EMBEDDING_MODEL, VoyageBudgetError, VoyageClient, VoyageError
from ingest import embed
from ingest.chunk import Chunk, ChunkedDocs, ChunkSettings
from ingest.embed import TEXT_ONLY_MODEL, EmbedPlan, batches, plan_embedding, run_embedding
from tests.conftest import TEST_DATABASE_URL
from tests.fake_voyage import FakeVoyage, fake_vector

pytestmark = pytest.mark.anyio

KEY = "pa-test-key"

BUDGET = 200_000_000

BATCH = 10_000


def make_chunk(number: int, text: str | None = None, tokens: int = 100) -> Chunk:
    body = text or f"Install Umbraco › Step {number}\n\nStep {number} of the install."
    return Chunk(
        id=f"install.md#step-{number}:1",
        url=f"https://docs.umbraco.com/umbraco-cms/17.latest/install#step-{number}",
        title="Install Umbraco",
        trail=["Install Umbraco", f"Step {number}"],
        text=body,
        tokens=tokens,
        hash=f"{number:064d}" if text is None else f"{number:063d}x",
    )


async def no_wait(_: float) -> None:
    return None


async def embed_all(
    database: async_sessionmaker[AsyncSession],
    voyage: FakeVoyage,
    chunks: list[Chunk],
    budget: int = BUDGET,
    **options: Any,
) -> embed.EmbedResult:
    async with database() as session:
        plan = await plan_embedding(session, chunks)
    async with voyage.client() as http:
        client = VoyageClient(http, KEY, database, budget, retry_delay=0, sleep=no_wait)
        return await run_embedding(database, client, plan, **options)


async def stored(database: async_sessionmaker[AsyncSession]) -> dict[str, StoredChunk]:
    async with database() as session:
        rows = (await session.scalars(select(StoredChunk))).all()
    return {row.id: row for row in rows}


async def test_the_first_run_embeds_every_chunk(database: async_sessionmaker[AsyncSession]) -> None:
    voyage = FakeVoyage()
    chunks = [make_chunk(number) for number in range(5)]

    result = await embed_all(database, voyage, chunks)

    rows = await stored(database)
    assert result.embedded == 5
    assert set(rows) == {chunk.id for chunk in chunks}
    first = rows[chunks[0].id]
    assert first.model == EMBEDDING_MODEL
    assert first.trail == chunks[0].trail
    assert first.embedding is not None
    assert len(first.embedding) == EMBEDDING_DIMENSIONS
    assert list(first.embedding) == pytest.approx(fake_vector(chunks[0].text))


async def test_a_second_run_sends_nothing(database: async_sessionmaker[AsyncSession]) -> None:
    chunks = [make_chunk(number) for number in range(5)]
    await embed_all(database, FakeVoyage(), chunks)
    voyage = FakeVoyage()

    result = await embed_all(database, voyage, chunks)

    assert voyage.requests == []
    assert (result.embedded, result.unchanged) == (0, 5)


async def test_changed_chunks_are_embedded_again_and_removed_ones_deleted(
    database: async_sessionmaker[AsyncSession],
) -> None:
    await embed_all(database, FakeVoyage(), [make_chunk(number) for number in range(3)])
    changed = make_chunk(1, text="Install Umbraco › Step 1\n\nNew wording.")
    voyage = FakeVoyage()

    result = await embed_all(database, voyage, [make_chunk(0), changed])

    rows = await stored(database)
    assert voyage.texts == [changed.text]
    assert (result.embedded, result.deleted, result.unchanged) == (1, 1, 1)
    assert set(rows) == {make_chunk(0).id, changed.id}
    assert rows[changed.id].text == changed.text


async def test_requests_use_document_type_the_model_and_small_batches(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage()
    chunks = [make_chunk(number, tokens=300) for number in range(10)]

    await embed_all(database, voyage, chunks, batch_tokens=1_000)

    assert len(voyage.requests) == 4
    assert all(request["input_type"] == "document" for request in voyage.requests)
    assert all(request["model"] == EMBEDDING_MODEL for request in voyage.requests)
    assert all(request["output_dimension"] == EMBEDDING_DIMENSIONS for request in voyage.requests)
    assert voyage.headers[0] == f"Bearer {KEY}"
    assert voyage.texts == [chunk.text for chunk in chunks]


def test_batches_stay_under_both_limits() -> None:
    chunks = [make_chunk(number, tokens=40) for number in range(300)]

    groups = batches(chunks, max_chunks=128, max_tokens=2_000)

    assert all(len(group) <= 128 for group in groups)
    assert all(sum(chunk.tokens for chunk in group) <= 2_000 for group in groups)
    assert [chunk for group in groups for chunk in group] == chunks


async def test_vectors_of_the_wrong_size_are_refused(
    database: async_sessionmaker[AsyncSession],
) -> None:
    with pytest.raises(VoyageError, match="1024 numbers"):
        await embed_all(database, FakeVoyage(dimensions=512), [make_chunk(0)])

    assert await stored(database) == {}


async def test_a_stopped_run_keeps_the_batches_it_finished(
    database: async_sessionmaker[AsyncSession],
) -> None:
    chunks = [make_chunk(number, tokens=600) for number in range(3)]

    with pytest.raises(VoyageError, match="401"):
        await embed_all(database, FakeVoyage(refuse_call=3), chunks, batch_tokens=1_000)

    assert set(await stored(database)) == {chunks[0].id, chunks[1].id}


async def test_a_run_past_the_budget_stops_before_any_request(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage()
    chunks = [make_chunk(number) for number in range(3)]
    worst_case = sum(len(chunk.text) for chunk in chunks)

    with pytest.raises(VoyageBudgetError, match="Nothing was sent"):
        await embed_all(database, voyage, chunks, budget=worst_case - 1)

    assert voyage.calls == 0
    assert await stored(database) == {}
    async with database() as session:
        assert await session.scalar(select(func.count()).select_from(VoyageCall)) == 0


def write_chunks(folder: Path, chunks: list[Chunk]) -> None:
    docs = ChunkedDocs(
        repo="umbraco/UmbracoDocs",
        commit="abc1234def",
        folder="17/umbraco-cms",
        site_url="https://docs.umbraco.com/umbraco-cms/17.latest",
        settings=ChunkSettings(),
        chunks=chunks,
    )
    (folder / "chunks.json").write_text(docs.model_dump_json(), encoding="utf-8")


def use_settings(monkeypatch: pytest.MonkeyPatch, key: str | None) -> None:
    settings = Settings.model_construct(
        database_url=TEST_DATABASE_URL,
        voyage_api_key=SecretStr(key) if key else None,
        voyage_token_budget=BUDGET,
    )
    monkeypatch.setattr(embed, "get_settings", lambda: settings)


def test_a_missing_key_stops_before_any_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_chunks(tmp_path, [make_chunk(0)])
    monkeypatch.setattr(embed, "DOCS_DIR", tmp_path)
    use_settings(monkeypatch, None)

    assert embed.main([]) == 1
    assert "VOYAGE_API_KEY" in capsys.readouterr().err


async def test_a_dry_run_sends_and_saves_nothing(
    database: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_chunks(tmp_path, [make_chunk(0), make_chunk(1)])
    monkeypatch.setattr(embed, "DOCS_DIR", tmp_path)
    use_settings(monkeypatch, KEY)

    assert await embed.embed_docs(dry_run=True, batch_tokens=10_000) == 0

    output = capsys.readouterr().out
    assert "2 chunks to embed" in output
    assert f"0 of {BUDGET:,} tokens" in output
    async with database() as session:
        assert await session.scalar(select(func.count()).select_from(StoredChunk)) == 0
        assert await session.scalar(select(func.count()).select_from(VoyageCall)) == 0


def test_the_command_stops_without_chunks_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(embed, "DOCS_DIR", tmp_path)
    use_settings(monkeypatch, KEY)

    assert embed.main(["--dry-run"]) == 1
    assert "python -m ingest.chunk" in capsys.readouterr().err


def test_the_plan_counts_tokens_and_the_worst_case() -> None:
    chunks = [make_chunk(0, tokens=10), make_chunk(1, tokens=5)]
    plan = EmbedPlan(to_embed=chunks, to_delete=[], unchanged=0)

    assert plan.tokens == 15
    assert plan.worst_case == sum(len(chunk.text) for chunk in chunks)


async def test_text_only_saves_chunks_for_keyword_search_without_voyage(
    database: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    chunks = [make_chunk(0), make_chunk(1)]
    write_chunks(tmp_path, chunks)
    monkeypatch.setattr(embed, "DOCS_DIR", tmp_path)
    use_settings(monkeypatch, None)

    assert await embed.embed_docs(dry_run=False, batch_tokens=BATCH, text_only=True) == 0

    rows = await stored(database)
    assert set(rows) == {chunk.id for chunk in chunks}
    assert all(row.model == TEXT_ONLY_MODEL and row.embedding is None for row in rows.values())
    assert "No Voyage calls" in capsys.readouterr().out
    async with database() as session:
        hits = await keyword_search(session, "install step")
        assert {hit.chunk_id for hit in hits} == {chunk.id for chunk in chunks}
        assert await session.scalar(select(func.count()).select_from(VoyageCall)) == 0


async def test_a_second_text_only_run_keeps_the_chunks_and_a_real_run_embeds_them(
    database: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    chunks = [make_chunk(0), make_chunk(1)]
    write_chunks(tmp_path, chunks)
    monkeypatch.setattr(embed, "DOCS_DIR", tmp_path)
    use_settings(monkeypatch, None)
    await embed.embed_docs(dry_run=False, batch_tokens=BATCH, text_only=True)

    await embed.embed_docs(dry_run=False, batch_tokens=BATCH, text_only=True)
    result = await embed_all(database, FakeVoyage(), chunks)

    assert "0 chunks to save as text only, 0 to delete, 2 unchanged" in capsys.readouterr().out
    assert result.embedded == 2
    rows = await stored(database)
    assert all(row.model == EMBEDDING_MODEL and row.embedding is not None for row in rows.values())


async def test_text_only_refuses_a_table_with_embedded_chunks(
    database: async_sessionmaker[AsyncSession],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [make_chunk(0), make_chunk(1)]
    await embed_all(database, FakeVoyage(), chunks)
    write_chunks(tmp_path, [make_chunk(0, text="Install Umbraco › Step 0\n\nNew wording.")])
    monkeypatch.setattr(embed, "DOCS_DIR", tmp_path)
    use_settings(monkeypatch, None)

    with pytest.raises(embed.EmbedError, match="already holds chunks embedded with voyage-4"):
        await embed.embed_docs(dry_run=False, batch_tokens=BATCH, text_only=True)

    rows = await stored(database)
    assert set(rows) == {chunk.id for chunk in chunks}
    assert all(row.model == EMBEDDING_MODEL and row.embedding is not None for row in rows.values())


def test_text_only_takes_no_model(capsys: pytest.CaptureFixture[str]) -> None:
    assert embed.main(["--text-only", "--model", "voyage-4-lite", "--schema", "exp_lite"]) == 1
    assert "takes no --model" in capsys.readouterr().err
