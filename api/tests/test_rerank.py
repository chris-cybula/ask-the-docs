# Tests: reranking and the full search pipeline
# The output follows the reranker's scores and carries them; chunks under the 0.55 threshold are dropped (all of them for an
# off-topic question, though the best of them are kept as closest); at most 5 are kept; a rerank error or a missing key keeps
# the hybrid order with a note; the request sends rerank-3 with the question and chunk texts and is logged under the token
# budget; and /search?mode=rerank runs hybrid → rerank → top 5 end to end.

from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.main import app, get_voyage
from app.search.hybrid import SearchHit
from app.search.rerank import RERANK_THRESHOLD, rerank_hits
from app.tables import StoredChunk, VoyageCall
from app.voyage import RERANK_MODEL, VoyageClient
from tests.fake_voyage import RerankVoyage, direction

pytestmark = pytest.mark.anyio

KEY = "pa-test-key"


async def no_wait(_: float) -> None:
    return None


def hit(chunk_id: str) -> SearchHit:
    return SearchHit(
        id=chunk_id,
        url=f"https://docs.example/{chunk_id}",
        trail=[chunk_id],
        text=f"Text {chunk_id}",
        score=0.03,
    )


async def rerank_with(
    database: async_sessionmaker[AsyncSession],
    fake: RerankVoyage,
    hits: list[SearchHit],
    keep: int = 5,
) -> Any:
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)) as http:
        client = VoyageClient(
            http, KEY, database, 1_000_000, retry_delay=0, sleep=no_wait, max_retries=2
        )
        return await rerank_hits(client, "How do I create a Block List?", hits, keep)


async def test_the_output_follows_the_rerankers_scores(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = RerankVoyage({"Text a": 0.70, "Text b": 0.60, "Text c": 0.90})

    result = await rerank_with(database, fake, [hit("a"), hit("b"), hit("c")])

    assert [found.id for found in result.hits] == ["c", "a", "b"]
    assert [found.rerank_score for found in result.hits] == [0.90, 0.70, 0.60]
    assert result.fallback is None


async def test_chunks_under_the_threshold_are_dropped(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = RerankVoyage(
        {"Text a": 0.80, "Text b": RERANK_THRESHOLD - 0.01, "Text c": RERANK_THRESHOLD}
    )

    result = await rerank_with(database, fake, [hit("a"), hit("b"), hit("c")])

    assert [found.id for found in result.hits] == ["a", "c"]


async def test_an_off_topic_question_keeps_nothing(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = RerankVoyage({"Text a": 0.46, "Text b": 0.30})

    result = await rerank_with(database, fake, [hit("a"), hit("b")])

    assert result.hits == []
    assert [found.id for found in result.closest] == ["a", "b"]
    assert result.fallback is None


async def test_at_most_five_are_kept(database: async_sessionmaker[AsyncSession]) -> None:
    hits = [hit(f"chunk-{number}") for number in range(8)]
    fake = RerankVoyage({f"Text chunk-{number}": 0.9 - number * 0.01 for number in range(8)})

    result = await rerank_with(database, fake, hits)

    assert [found.id for found in result.hits] == [f"chunk-{number}" for number in range(5)]


async def test_a_rerank_error_falls_back_to_the_hybrid_order(
    database: async_sessionmaker[AsyncSession],
) -> None:
    hits = [hit(f"chunk-{number}") for number in range(7)]
    fake = RerankVoyage({}, statuses=[503, 503, 503])

    result = await rerank_with(database, fake, hits)

    assert [found.id for found in result.hits] == [f"chunk-{number}" for number in range(5)]
    assert all(found.rerank_score is None for found in result.hits)
    assert "reranking failed" in result.fallback
    async with database() as session:
        call = (await session.scalars(select(VoyageCall))).one()
    assert (call.purpose, call.model, call.status, call.tokens) == (
        "rerank",
        RERANK_MODEL,
        "failed",
        0,
    )


async def test_no_key_keeps_the_hybrid_order() -> None:
    result = await rerank_hits(None, "question", [hit("a"), hit("b")])

    assert [found.id for found in result.hits] == ["a", "b"]
    assert result.fallback is not None
    assert "VOYAGE_API_KEY" in result.fallback


async def test_the_request_sends_rerank_3_and_is_counted(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = RerankVoyage({"Text a": 0.9})

    await rerank_with(database, fake, [hit("a"), hit("b")])

    assert fake.requests == [
        {
            "query": "How do I create a Block List?",
            "documents": ["Text a", "Text b"],
            "model": RERANK_MODEL,
        }
    ]
    async with database() as session:
        call = (await session.scalars(select(VoyageCall))).one()
    assert (call.purpose, call.status, call.tokens, call.texts) == ("rerank", "answered", 42, 2)


async def test_no_hits_means_no_rerank_call(database: async_sessionmaker[AsyncSession]) -> None:
    fake = RerankVoyage({})

    result = await rerank_with(database, fake, [])

    assert result.hits == []
    assert fake.requests == []


CHUNKS = {
    "block-list.md:1": ("Block List › Create", "Create a Block List in the backoffice.", 10),
    "block-grid.md:1": ("Block Grid › Create", "Create a Block Grid layout.", 20),
    "media.md:1": ("Media › Upload", "Upload media files.", 80),
}


@pytest.fixture
async def chunks(database: async_sessionmaker[AsyncSession]) -> async_sessionmaker[AsyncSession]:
    async with database() as session:
        for chunk_id, (header, body, angle) in CHUNKS.items():
            session.add(
                StoredChunk(
                    id=chunk_id,
                    url=f"https://docs.example/{chunk_id}",
                    title=header.split(" › ")[0],
                    trail=header.split(" › "),
                    text=f"{header}\n\n{body}",
                    tokens=10,
                    hash=chunk_id.ljust(64, "0")[:64],
                    model="voyage-4",
                    embedding=direction(angle),
                )
            )
        await session.commit()
    return database


@pytest.fixture
def pipeline_voyage(database: async_sessionmaker[AsyncSession]) -> Iterator[RerankVoyage]:
    fake = RerankVoyage(
        {
            "Block Grid › Create\n\nCreate a Block Grid layout.": 0.62,
            "Block List › Create\n\nCreate a Block List in the backoffice.": 0.93,
            "Media › Upload\n\nUpload media files.": 0.20,
        }
    )

    async def fake_client() -> AsyncIterator[VoyageClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handle)) as http:
            yield VoyageClient(
                http, KEY, database, 1_000_000, retry_delay=0, sleep=no_wait, max_retries=2
            )

    app.dependency_overrides[get_voyage] = fake_client
    yield fake
    app.dependency_overrides.pop(get_voyage, None)


async def test_search_runs_hybrid_then_rerank_then_top_5(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], pipeline_voyage: RerankVoyage
) -> None:
    response = await client.get("/search", params={"q": "create a block list", "mode": "rerank"})

    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == "rerank"
    assert [found["id"] for found in body["results"]] == ["block-list.md:1", "block-grid.md:1"]
    assert body["results"][0]["rerank_score"] == 0.93
    assert len(pipeline_voyage.requests[0]["documents"]) == 3
