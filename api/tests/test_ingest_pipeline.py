# Tests: whole ingest pipeline
# Runs parse → chunk → embed (fake Voyage) → Postgres on tests/fixtures/mini-docs, a small copy of real-looking docs pages
# with front matter, GitBook tags, an include, an empty section, duplicate headings, a code block bigger than one chunk,
# a hidden empty page and a page missing from SUMMARY.md. Checks that every stage hands the next one what it needs:
# only published pages arrive, every chunk links to its page and anchor, a second run changes and embeds nothing,
# editing one page re-embeds only its changed chunks, a page dropped from SUMMARY.md loses its chunks,
# and the stored chunks are found by keyword search.

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.search.keyword import keyword_search
from app.tables import StoredChunk
from app.voyage import VoyageClient
from ingest.chunk import Chunk, ChunkSettings, chunk_docs
from ingest.download import DocsFile, Manifest, git_blob_sha
from ingest.embed import EmbedResult, plan_embedding, run_embedding
from ingest.parse import page_url, parse_docs
from ingest.source import DocsSource
from tests.fake_voyage import FakeVoyage

pytestmark = pytest.mark.anyio

FIXTURE = Path(__file__).parent / "fixtures" / "mini-docs"

SITE = "https://docs.umbraco.com/umbraco-cms/17.latest"

SOURCE = DocsSource(
    repo="umbraco/UmbracoDocs", commit="abc1234def", folder="17/umbraco-cms", site_url=SITE
)

KEY = "pa-test-key"

BUDGET = 200_000_000

PUBLISHED_WITH_TEXT = {
    "README.md",
    "get-started/install.md",
    "get-started/configuration.md",
    "extend/composers.md",
}


def write_docs(docs_dir: Path, changes: dict[str, str] | None = None) -> None:
    files = {
        path.relative_to(FIXTURE).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(FIXTURE.rglob("*"))
        if path.is_file()
    }
    files.update(changes or {})
    entries = []
    for relative, text in files.items():
        target = docs_dir / "pages" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = text.replace("\r\n", "\n").encode("utf-8")
        target.write_bytes(content)
        entries.append(DocsFile(path=relative, sha=git_blob_sha(content), size=len(content)))
    manifest = Manifest(
        repo=SOURCE.repo, commit=SOURCE.commit, folder=SOURCE.folder, licence="MIT", files=entries
    )
    (docs_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")


def fixture_page(relative: str) -> str:
    return (FIXTURE / relative).read_text(encoding="utf-8").replace("\r\n", "\n")


def ingest(docs_dir: Path, changes: dict[str, str] | None = None) -> list[Chunk]:
    write_docs(docs_dir, changes)
    return chunk_docs(parse_docs(docs_dir, SOURCE)).chunks


async def no_wait(_: float) -> None:
    return None


async def embed(
    database: async_sessionmaker[AsyncSession], voyage: FakeVoyage, chunks: list[Chunk]
) -> EmbedResult:
    async with database() as session:
        plan = await plan_embedding(session, chunks)
    async with voyage.client() as http:
        client = VoyageClient(http, KEY, database, BUDGET, retry_delay=0, sleep=no_wait)
        return await run_embedding(database, client, plan)


async def stored(database: async_sessionmaker[AsyncSession]) -> dict[str, StoredChunk]:
    async with database() as session:
        rows = (await session.scalars(select(StoredChunk))).all()
    return {row.id: row for row in rows}


def page_of(chunk_id: str) -> str:
    return chunk_id.rpartition(":")[0].partition("#")[0]


def anchor_of(chunk_id: str) -> str:
    return chunk_id.rpartition(":")[0].partition("#")[2]


async def test_the_fixture_runs_through_parse_chunk_and_embed(
    tmp_path: Path, database: async_sessionmaker[AsyncSession]
) -> None:
    chunks = ingest(tmp_path)
    voyage = FakeVoyage()

    result = await embed(database, voyage, chunks)

    rows = await stored(database)
    assert result.embedded == len(chunks) == len(rows)
    assert sorted(voyage.texts) == sorted(chunk.text for chunk in chunks)
    assert {page_of(chunk.id) for chunk in chunks} == PUBLISHED_WITH_TEXT
    for chunk in chunks:
        row = rows[chunk.id]
        assert (row.url, row.trail, row.text, row.hash) == (
            chunk.url,
            chunk.trail,
            chunk.text,
            chunk.hash,
        )
        assert "{%" not in chunk.text
        assert chunk.tokens <= ChunkSettings().max_tokens


async def test_stage_edge_cases_survive_the_whole_pipeline(tmp_path: Path) -> None:
    chunks = ingest(tmp_path)
    by_id = {chunk.id: chunk for chunk in chunks}

    assert "Fundamentals course" in by_id["get-started/install.md#create-a-project:1"].text
    assert not any("empty-section" in chunk.id for chunk in chunks)
    assert not any(page_of(chunk.id) == "extend/coming-soon.md" for chunk in chunks)
    assert not any("old-install" in chunk.id for chunk in chunks)
    code_chunks = [chunk for chunk in chunks if anchor_of(chunk.id) == "register-many-services"]
    assert len(code_chunks) >= 2
    for chunk in code_chunks:
        assert chunk.text.count("```") % 2 == 0


async def test_every_chunk_links_to_its_page_and_anchor(tmp_path: Path) -> None:
    chunks = ingest(tmp_path)

    for chunk in chunks:
        anchor = anchor_of(chunk.id)
        expected = page_url(SITE, page_of(chunk.id)) + (f"#{anchor}" if anchor else "")
        assert chunk.url == expected
    configuration = [
        chunk for chunk in chunks if page_of(chunk.id) == "get-started/configuration.md"
    ]
    assert [anchor_of(chunk.id) for chunk in configuration] == [
        "",
        "example",
        "example-1",
        "connection-strings",
    ]
    assert len({chunk.id for chunk in chunks}) == len(chunks)


async def test_a_second_run_changes_nothing_and_embeds_nothing(
    tmp_path: Path, database: async_sessionmaker[AsyncSession]
) -> None:
    first = ingest(tmp_path)
    await embed(database, FakeVoyage(), first)
    before = await stored(database)
    voyage = FakeVoyage()

    second = ingest(tmp_path)
    result = await embed(database, voyage, second)

    after = await stored(database)
    assert second == first
    assert (result.embedded, result.deleted, result.unchanged) == (0, 0, len(first))
    assert voyage.calls == 0
    assert {key: row.embedded_at for key, row in after.items()} == {
        key: row.embedded_at for key, row in before.items()
    }


async def test_editing_one_page_re_embeds_only_its_changed_chunks(
    tmp_path: Path, database: async_sessionmaker[AsyncSession]
) -> None:
    await embed(database, FakeVoyage(), ingest(tmp_path))
    edited = fixture_page("get-started/configuration.md").replace(
        "SQLite works for a quick start", "SQLite is fine for a quick start"
    )
    voyage = FakeVoyage()

    chunks = ingest(tmp_path, {"get-started/configuration.md": edited})
    result = await embed(database, voyage, chunks)

    changed = [chunk for chunk in chunks if "SQLite is fine" in chunk.text]
    assert [chunk.id for chunk in changed] == ["get-started/configuration.md#connection-strings:1"]
    assert (result.embedded, result.deleted) == (1, 0)
    assert voyage.texts == [changed[0].text]
    assert (await stored(database))[changed[0].id].hash == changed[0].hash


async def test_a_page_dropped_from_the_summary_loses_its_chunks(
    tmp_path: Path, database: async_sessionmaker[AsyncSession]
) -> None:
    await embed(database, FakeVoyage(), ingest(tmp_path))
    summary = fixture_page("SUMMARY.md").replace("* [Composers](extend/composers.md)\n", "")
    voyage = FakeVoyage()

    chunks = ingest(tmp_path, {"SUMMARY.md": summary})
    result = await embed(database, voyage, chunks)

    rows = await stored(database)
    assert result.embedded == 0
    assert result.deleted > 0
    assert voyage.calls == 0
    assert not any(page_of(chunk_id) == "extend/composers.md" for chunk_id in rows)
    assert set(rows) == {chunk.id for chunk in chunks}


async def test_stored_chunks_are_found_by_keyword_search(
    tmp_path: Path, database: async_sessionmaker[AsyncSession]
) -> None:
    await embed(database, FakeVoyage(), ingest(tmp_path))

    async with database() as session:
        settings_hits = await keyword_search(session, "umbracoDbDSN", limit=3)
        composer_hits = await keyword_search(session, "IComposer", limit=3)

    assert settings_hits[0].chunk_id == "get-started/configuration.md#connection-strings:1"
    assert page_of(composer_hits[0].chunk_id) == "extend/composers.md"
