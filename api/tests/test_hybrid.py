# Tests: hybrid search and /search modes
# RRF (Reciprocal Rank Fusion) as a pure function: a chunk found by both searches ranks above one found by only one, rank 1
# beats rank 10 in the same list, one empty list leaves the other's order, and a repeated id counts once. Through /search:
# hybrid mode merges both searches with each chunk's keyword and vector rank, keyword mode needs no Voyage key, hybrid mode
# falls back to keyword results with a note when Voyage is down or the key is missing, and an unknown mode is refused.

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.main import app, get_voyage
from app.search.hybrid import RRF_K, Fused, rrf_merge
from app.tables import StoredChunk
from app.voyage import VoyageClient
from tests.fake_voyage import QueryVoyage, direction

pytestmark = pytest.mark.anyio

KEY = "pa-test-key"

QUESTION = "upgrade to 17"

CHUNKS = {
    "keyword.md:1": (
        ["Upgrade to 17", "Steps"],
        "Upgrade to 17 by following each upgrade step.",
        80,
    ),
    "both.md:1": (["Upgrading", "Version 17"], "Read this before you upgrade to 17.", 20),
    "vector.md:1": (["Moving on", "New releases"], "Moving a site to the newest release.", 10),
    "filler-a.md:1": (["Filler", "A"], "Media folders and images.", 30),
    "filler-b.md:1": (["Filler", "B"], "Members and groups.", 35),
    "filler-c.md:1": (["Filler", "C"], "Dictionary items and languages.", 40),
}


def ids(merged: list[Fused]) -> list[str]:
    return [item.chunk_id for item in merged]


def test_a_chunk_found_by_both_ranks_above_one_found_by_only_one() -> None:
    merged = rrf_merge({"keyword": ["only-keyword", "both"], "vector": ["only-vector", "both"]})

    assert ids(merged)[0] == "both"
    assert merged[0].score == pytest.approx(2 / (RRF_K + 2))
    assert merged[0].ranks == {"keyword": 2, "vector": 2}


def test_rank_1_beats_rank_10_in_the_same_list() -> None:
    chunk_ids = [f"chunk-{rank}" for rank in range(1, 11)]

    merged = rrf_merge({"vector": chunk_ids})

    assert ids(merged) == chunk_ids
    assert merged[0].score == pytest.approx(1 / (RRF_K + 1))
    assert merged[-1].score == pytest.approx(1 / (RRF_K + 10))


@pytest.mark.parametrize("empty", ["keyword", "vector"])
def test_works_when_one_list_is_empty(empty: str) -> None:
    other = "vector" if empty == "keyword" else "keyword"

    merged = rrf_merge({empty: [], other: ["a", "b", "c"]})

    assert ids(merged) == ["a", "b", "c"]
    assert all(item.ranks == {other: rank} for rank, item in enumerate(merged, start=1))


def test_a_repeated_id_in_one_list_counts_once() -> None:
    merged = rrf_merge({"keyword": ["a", "a", "b"]})

    assert merged[0].score == pytest.approx(1 / (RRF_K + 1))
    assert merged[0].ranks == {"keyword": 1}


def test_both_lists_empty_gives_nothing() -> None:
    assert rrf_merge({"keyword": [], "vector": []}) == []


async def no_wait(_: float) -> None:
    return None


@pytest.fixture
async def chunks(database: async_sessionmaker[AsyncSession]) -> async_sessionmaker[AsyncSession]:
    async with database() as session:
        for chunk_id, (trail, body, angle) in CHUNKS.items():
            session.add(
                StoredChunk(
                    id=chunk_id,
                    url=f"https://docs.example/{chunk_id}",
                    title=trail[0],
                    trail=trail,
                    text=f"{' › '.join(trail)}\n\n{body}",
                    tokens=10,
                    hash=chunk_id.ljust(64, "0")[:64],
                    model="voyage-4",
                    embedding=direction(angle),
                )
            )
        await session.commit()
    return database


@pytest.fixture
def voyage(database: async_sessionmaker[AsyncSession]) -> Iterator[QueryVoyage]:
    fake = QueryVoyage(direction(0))

    async def fake_client() -> AsyncIterator[VoyageClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)) as http:
            yield VoyageClient(
                http, KEY, database, 1_000_000, retry_delay=0, sleep=no_wait, max_retries=2
            )

    app.dependency_overrides[get_voyage] = fake_client
    yield fake
    app.dependency_overrides.pop(get_voyage, None)


@pytest.fixture
def no_key() -> Iterator[None]:
    app.dependency_overrides[get_settings] = lambda: Settings(voyage_api_key=None)
    yield
    app.dependency_overrides.pop(get_settings, None)


async def test_hybrid_mode_merges_both_searches(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    response = await client.get("/search", params={"q": QUESTION})

    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == "hybrid"
    assert body["fallback"] is None
    results = {hit["id"]: hit for hit in body["results"]}
    assert body["results"][0]["id"] == "both.md:1"
    assert results["both.md:1"]["keyword_rank"] is not None
    assert results["both.md:1"]["vector_rank"] is not None
    assert results["vector.md:1"]["keyword_rank"] is None
    assert results["vector.md:1"]["vector_rank"] == 1
    assert [request["input_type"] for request in voyage.requests] == ["query"]


async def test_keyword_mode_needs_no_voyage_key(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], no_key: None
) -> None:
    response = await client.get("/search", params={"q": QUESTION, "mode": "keyword"})

    body = response.json()
    assert response.status_code == 200
    assert {hit["id"] for hit in body["results"]} == {"keyword.md:1", "both.md:1"}
    assert all(hit["vector_rank"] is None for hit in body["results"])


async def test_hybrid_mode_falls_back_to_keyword_when_voyage_is_down(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    voyage.statuses = [503, 503, 503]

    response = await client.get("/search", params={"q": QUESTION})

    body = response.json()
    assert response.status_code == 200
    assert "vector search failed" in body["fallback"]
    assert {hit["id"] for hit in body["results"]} == {"keyword.md:1", "both.md:1"}


async def test_hybrid_mode_falls_back_to_keyword_without_a_key(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], no_key: None
) -> None:
    response = await client.get("/search", params={"q": QUESTION})

    body = response.json()
    assert response.status_code == 200
    assert "VOYAGE_API_KEY" in body["fallback"]
    assert {hit["id"] for hit in body["results"]} == {"keyword.md:1", "both.md:1"}


async def test_hybrid_mode_returns_vector_results_when_keywords_find_nothing(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    response = await client.get("/search", params={"q": "zebra", "limit": 3})

    body = response.json()
    assert body["fallback"] is None
    assert [hit["id"] for hit in body["results"]] == ["vector.md:1", "both.md:1", "filler-a.md:1"]


async def test_an_unknown_mode_is_refused(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    response = await client.get("/search", params={"q": QUESTION, "mode": "fuzzy"})

    assert response.status_code == 422
    assert voyage.requests == []
