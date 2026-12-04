# Tests: keyword search
# An exact API name finds its chunk first, "installing" finds a chunk that says "install", a heading match ranks above
# a body match, code names match whole and by their parts (appsettings.json, appsettings, Umbraco.Cms.Core,
# umbraco-package.json), questions with no searchable words (empty, symbols, only stop words) return nothing, results are
# ordered by score and cut at the limit, and the question is split on code-name separators without breaking "-excluded" words.
# A full question matches chunks that contain only some of its words, chunks with more of them rank higher, and the
# AND query from websearch_to_tsquery becomes an OR query that keeps phrases whole and -excluded words required absent,
# and drops "umbraco" unless it is the only word or inside a phrase.

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.search.keyword import any_word_query, keyword_search, search_text
from app.tables import EMBEDDING_DIMENSIONS, StoredChunk

pytestmark = pytest.mark.anyio

CHUNKS = {
    "config.md#settings:1": (
        ["Configuration", "Settings"],
        "Configuration › Settings\n\nEdit appsettings.json to change the site settings.",
    ),
    "services.md#core:1": (
        ["Services", "Core"],
        "Services › Core\n\nThe ContentService lives in Umbraco.Cms.Core.Services.",
    ),
    "packages.md#manifest:1": (
        ["Packages", "Manifest"],
        "Packages › Manifest\n\nRegister the extension in umbraco-package.json.",
    ),
    "cloud.md#deploy:1": (
        ["Cloud", "Deploy"],
        "Cloud › Deploy\n\nDeploy the site to Umbraco Cloud.",
    ),
    "content-service.md#save:1": (
        ["Content", "Saving"],
        "Content › Saving\n\nCall IContentService.Save() to store a page.",
    ),
    "setup.md#packages:1": (
        ["Setup", "Packages"],
        "Setup › Packages\n\nRun dotnet add package to install the starter kit.",
    ),
    "media.md#upload:1": (
        ["Media", "Upload"],
        "Media › Upload\n\nUpload files from your computer.",
    ),
    "files.md#folders:1": (
        ["Files", "Folders"],
        "Files › Folders\n\nFolders can hold media items next to documents.",
    ),
}


@pytest.fixture
async def chunks(database: async_sessionmaker[AsyncSession]) -> async_sessionmaker[AsyncSession]:
    async with database() as session:
        for chunk_id, (trail, body) in CHUNKS.items():
            session.add(
                StoredChunk(
                    id=chunk_id,
                    url=f"https://docs.example/{chunk_id}",
                    title=trail[0],
                    trail=trail,
                    text=body,
                    tokens=20,
                    hash=chunk_id.ljust(64, "0")[:64],
                    model="test",
                    embedding=[0.0] * EMBEDDING_DIMENSIONS,
                )
            )
        await session.commit()
    return database


async def search(
    database: async_sessionmaker[AsyncSession], question: str, limit: int = 10
) -> list[str]:
    async with database() as session:
        return [hit.chunk_id for hit in await keyword_search(session, question, limit)]


async def test_an_exact_api_name_finds_its_chunk_first(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    assert (await search(chunks, "IContentService"))[0] == "content-service.md#save:1"


async def test_installing_finds_a_chunk_that_says_install(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    assert await search(chunks, "installing") == ["setup.md#packages:1"]


async def test_a_heading_match_ranks_above_a_body_match(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    assert await search(chunks, "media") == ["media.md#upload:1", "files.md#folders:1"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("appsettings.json", "config.md#settings:1"),
        ("where is appsettings", "config.md#settings:1"),
        ("Umbraco.Cms.Core", "services.md#core:1"),
        ("Umbraco.Cms.Core.Services", "services.md#core:1"),
        ("umbraco-package.json", "packages.md#manifest:1"),
        ("umbraco package", "packages.md#manifest:1"),
    ],
)
async def test_code_names_match_whole_and_by_parts(
    chunks: async_sessionmaker[AsyncSession], question: str, expected: str
) -> None:
    assert (await search(chunks, question))[0] == expected


@pytest.mark.parametrize("question", ["", "   ", ":* && ((", "what is the"])
async def test_a_question_with_no_search_words_returns_nothing(
    chunks: async_sessionmaker[AsyncSession], question: str
) -> None:
    assert await search(chunks, question) == []


async def test_results_are_ordered_by_score_and_cut_at_the_limit(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    async with chunks() as session:
        hits = await keyword_search(session, "umbraco", limit=2)

    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


async def test_an_excluded_word_is_left_out(chunks: async_sessionmaker[AsyncSession]) -> None:
    found = await search(chunks, "deploy site -cloud")

    assert "cloud.md#deploy:1" not in found


def test_the_question_is_split_on_code_name_separators() -> None:
    assert search_text("Umbraco.Cms.Core/App~x@y") == "Umbraco Cms Core App x y"
    assert search_text("umbraco-package.json -cloud") == "umbraco package json -cloud"


async def test_a_question_matches_chunks_with_only_some_of_its_words(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    found = await search(chunks, "What goes in umbraco-package.json?")

    assert found[0] == "packages.md#manifest:1"


async def test_chunks_with_more_of_the_words_rank_higher(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    found = await search(chunks, "upload media files")

    assert found[0] == "media.md#upload:1"
    assert "files.md#folders:1" in found


@pytest.mark.parametrize(
    ("parsed", "expected"),
    [
        ("'instal' & 'site'", "'instal' | 'site'"),
        ("'upgrad' & 'umbraco' & '17'", "'upgrad' | '17'"),
        ("'umbraco'", "'umbraco'"),
        ("'umbraco' <-> 'cloud' & 'deploy'", "'umbraco' <-> 'cloud' | 'deploy'"),
        ("'content' <-> 'servic' & !'cloud'", "( 'content' <-> 'servic' ) & !'cloud'"),
        ("'deploy' & 'site' & !'cloud'", "( 'deploy' | 'site' ) & !'cloud'"),
        ("!'cloud'", ""),
        ("", ""),
    ],
)
def test_the_and_query_becomes_an_or_query(parsed: str, expected: str) -> None:
    assert any_word_query(parsed) == expected
