# Tests: vector search and GET /search in vector mode
# The stored chunks come back nearest first with id, link, trail, text and similarity as the score, the limit is respected,
# the question is embedded once with input_type "query" and voyage-4, and an empty question or a limit above 40 is refused
# before any Voyage call. A missing Voyage key, Voyage being down, a reached budget or chunks from another model each give
# a 503 with a clear message, and no stored chunks means no Voyage call.

import math
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.main import app, get_voyage
from app.search.vector import vector_search
from app.tables import StoredChunk
from app.voyage import VoyageClient
from tests.fake_voyage import QueryVoyage, direction

pytestmark = pytest.mark.anyio

KEY = "pa-test-key"

QUESTION_VECTOR = direction(0)

CHUNKS = {
    "far.md:1": direction(80),
    "near.md:1": direction(10),
    "middle.md:1": direction(45),
}


async def no_wait(_: float) -> None:
    return None


@pytest.fixture
async def chunks(database: async_sessionmaker[AsyncSession]) -> async_sessionmaker[AsyncSession]:
    async with database() as session:
        for chunk_id, vector in CHUNKS.items():
            session.add(
                StoredChunk(
                    id=chunk_id,
                    url=f"https://docs.example/{chunk_id}",
                    title=chunk_id,
                    trail=[chunk_id, "Section"],
                    text=f"Text of {chunk_id}",
                    tokens=5,
                    hash=chunk_id.ljust(64, "0")[:64],
                    model="voyage-4",
                    embedding=vector,
                )
            )
        await session.commit()
    return database


@pytest.fixture
def voyage(database: async_sessionmaker[AsyncSession]) -> Iterator[QueryVoyage]:
    fake = QueryVoyage(QUESTION_VECTOR)

    async def fake_client() -> AsyncIterator[VoyageClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)) as http:
            yield VoyageClient(
                http, KEY, database, 1_000_000, retry_delay=0, sleep=no_wait, max_retries=2
            )

    app.dependency_overrides[get_voyage] = fake_client
    yield fake
    app.dependency_overrides.pop(get_voyage, None)


async def test_search_returns_the_nearest_chunks_first(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    response = await client.get("/search", params={"mode": "vector", "q": "How do I install?"})

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "voyage-4"
    assert [hit["id"] for hit in body["results"]] == ["near.md:1", "middle.md:1", "far.md:1"]
    first = body["results"][0]
    assert first["url"] == "https://docs.example/near.md:1"
    assert first["trail"] == ["near.md:1", "Section"]
    assert first["text"] == "Text of near.md:1"
    assert first["score"] == pytest.approx(math.cos(math.radians(10)))
    similarities = [hit["score"] for hit in body["results"]]
    assert similarities == sorted(similarities, reverse=True)


@pytest.mark.parametrize("limit", [1, 2, 3])
async def test_the_limit_is_respected(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    voyage: QueryVoyage,
    limit: int,
) -> None:
    response = await client.get(
        "/search", params={"mode": "vector", "q": "install", "limit": limit}
    )

    expected = ["near.md:1", "middle.md:1", "far.md:1"][:limit]
    assert [hit["id"] for hit in response.json()["results"]] == expected


async def test_the_question_is_embedded_once_as_a_query(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    await client.get("/search", params={"mode": "vector", "q": "  How do I install?  "})

    assert len(voyage.requests) == 1
    request = voyage.requests[0]
    assert request["input_type"] == "query"
    assert request["input"] == ["How do I install?"]
    assert request["model"] == "voyage-4"


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
async def test_an_empty_question_is_rejected_before_any_api_call(
    database: async_sessionmaker[AsyncSession],
    chunks: async_sessionmaker[AsyncSession],
    question: str,
) -> None:
    fake = QueryVoyage(QUESTION_VECTOR)
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)) as http,
        database() as session,
    ):
        client = VoyageClient(http, KEY, database, 1_000_000, retry_delay=0, sleep=no_wait)
        with pytest.raises(ValueError, match="empty"):
            await vector_search(session, client, question)

    assert fake.requests == []


@pytest.mark.parametrize("params", [{"q": ""}, {"q": "   "}, {"q": "install", "limit": 41}, {}])
async def test_a_bad_request_is_refused_before_any_voyage_call(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    voyage: QueryVoyage,
    params: dict[str, Any],
) -> None:
    response = await client.get("/search", params=params)

    assert response.status_code == 422
    assert voyage.requests == []


async def test_voyage_being_down_gives_a_clear_503(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    voyage.statuses = [503, 503, 503]

    response = await client.get("/search", params={"mode": "vector", "q": "install"})

    assert response.status_code == 503
    assert "Voyage AI didn't answer" in response.json()["detail"]


async def test_a_missing_key_gives_a_clear_503(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession]
) -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(voyage_api_key=None)
    try:
        response = await client.get("/search", params={"mode": "vector", "q": "install"})
    finally:
        app.dependency_overrides.pop(get_settings, None)

    assert response.status_code == 503
    assert "VOYAGE_API_KEY isn't set" in response.json()["detail"]


async def test_a_reached_budget_gives_a_clear_503(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession]
) -> None:
    fake = QueryVoyage(QUESTION_VECTOR)

    async def broke_client() -> AsyncIterator[VoyageClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)) as http:
            yield VoyageClient(http, KEY, chunks, 0, retry_delay=0, sleep=no_wait)

    app.dependency_overrides[get_voyage] = broke_client
    try:
        response = await client.get("/search", params={"mode": "vector", "q": "install"})
    finally:
        app.dependency_overrides.pop(get_voyage, None)

    assert response.status_code == 503
    assert "budget" in response.json()["detail"]
    assert fake.requests == []


async def test_chunks_from_another_model_give_a_clear_503(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], voyage: QueryVoyage
) -> None:
    async with chunks.begin() as session:
        await session.execute(update(StoredChunk).values(model="voyage-3"))

    response = await client.get("/search", params={"mode": "vector", "q": "install"})

    assert response.status_code == 503
    assert "voyage-3" in response.json()["detail"]
    assert voyage.requests == []


async def test_no_stored_chunks_means_no_voyage_call(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = QueryVoyage(QUESTION_VECTOR)
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)) as http,
        database() as session,
    ):
        client = VoyageClient(http, KEY, database, 1_000_000, retry_delay=0, sleep=no_wait)
        assert await vector_search(session, client, "install") == []

    assert fake.requests == []
