# Tests: saved answers, feedback and the chat screen's extras
# Every answer from /ask and /ask/stream is saved with its question, chunks, cited chunks, model, prompt version and cost,
# "I don't know" included, and comes back with its id and a pipeline summary (found, kept, step times); feedback is saved
# with the answer, one vote per answer that a second vote replaces, with an optional comment; feedback for an unknown
# answer returns 404 and a vote other than up or down 422; sources carry a short snippet without the heading trail; and
# /docs/info counts pages and chunks.

import json
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.answer import SNIPPET_CHARS, snippet
from app.search.hybrid import SearchHit
from app.tables import Feedback, StoredAnswer
from ingest.source import UMBRACO_CMS_17
from tests.fake_claude import FakeClaude

pytestmark = pytest.mark.anyio

QUESTION = {"question": "How do I create a Block List?"}


async def saved_answers(database: async_sessionmaker[AsyncSession]) -> list[StoredAnswer]:
    async with database() as session:
        return list((await session.scalars(select(StoredAnswer).order_by(StoredAnswer.id))).all())


async def saved_feedback(database: async_sessionmaker[AsyncSession]) -> list[Feedback]:
    async with database() as session:
        return list((await session.scalars(select(Feedback))).all())


async def test_an_answer_is_saved_and_comes_back_with_its_id(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    body = (await client.post("/ask", json=QUESTION)).json()

    [row] = await saved_answers(database)
    assert body["id"] == row.id
    assert (row.endpoint, row.question, row.answer) == ("ask", QUESTION["question"], body["answer"])
    assert row.chunk_ids == [source["id"] for source in body["sources"]]
    assert row.cited_ids == [source["id"] for source in body["sources"] if source["cited"]]
    assert (row.model, row.prompt_version) == (body["model"], body["prompt_version"])
    assert (row.input_tokens, row.output_tokens) == (1000, 200)
    assert float(row.cost_usd or 0) == pytest.approx(0.0002)
    assert row.duration_ms >= 0


async def test_the_answer_carries_a_pipeline_summary(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], use_claude: FakeClaude
) -> None:
    body = (await client.post("/ask", json=QUESTION)).json()

    pipeline = body["pipeline"]
    assert pipeline["found"] >= pipeline["kept"] == len(body["sources"])
    assert pipeline["threshold"] == 0.55
    assert pipeline["search_ms"] >= 0
    assert pipeline["rerank_ms"] >= 0
    assert pipeline["answer_ms"] >= 0


async def test_an_i_dont_know_answer_is_saved_too(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    body = (await client.post("/ask", json={"question": "How do I bake sourdough bread?"})).json()

    [row] = await saved_answers(database)
    assert body["id"] == row.id
    assert row.dont_know == "below_threshold"
    assert row.model is None
    assert row.cost_usd is None


async def test_a_streamed_answer_is_saved_and_done_carries_its_id(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    response = await client.post("/ask/stream", json=QUESTION)

    done = next(
        json.loads(block.split("data: ", 1)[1])
        for block in response.text.split("\n\n")
        if block.startswith("event: done")
    )
    sources = next(
        json.loads(block.split("data: ", 1)[1])
        for block in response.text.split("\n\n")
        if block.startswith("event: sources")
    )
    [row] = await saved_answers(database)
    assert done["id"] == row.id
    assert row.endpoint == "ask-stream"
    assert sources["pipeline"]["kept"] == len(sources["sources"])


async def ask_once(client: AsyncClient) -> Any:
    return (await client.post("/ask", json=QUESTION)).json()


async def test_feedback_is_saved_with_the_answer(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    answer = await ask_once(client)

    response = await client.post(
        f"/answers/{answer['id']}/feedback", json={"vote": "down", "comment": "  Wrong page  "}
    )

    assert response.status_code == 200
    assert response.json() == {"answer_id": answer["id"], "vote": "down", "comment": "Wrong page"}
    [vote] = await saved_feedback(database)
    assert (vote.answer_id, vote.vote, vote.comment) == (answer["id"], "down", "Wrong page")


async def test_one_vote_per_answer_that_can_be_changed(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    answer = await ask_once(client)

    await client.post(f"/answers/{answer['id']}/feedback", json={"vote": "down", "comment": "x"})
    await client.post(f"/answers/{answer['id']}/feedback", json={"vote": "up"})

    [vote] = await saved_feedback(database)
    assert (vote.vote, vote.comment) == ("up", None)


async def test_feedback_for_an_unknown_answer_returns_404(
    client: AsyncClient, database: async_sessionmaker[AsyncSession]
) -> None:
    response = await client.post("/answers/9999/feedback", json={"vote": "up"})

    assert response.status_code == 404
    assert await saved_feedback(database) == []


async def test_a_vote_must_be_up_or_down(
    client: AsyncClient, database: async_sessionmaker[AsyncSession]
) -> None:
    response = await client.post("/answers/1/feedback", json={"vote": "meh"})

    assert response.status_code == 422


def test_a_snippet_drops_the_heading_trail_and_stays_short() -> None:
    long_body = "word " * 100
    hit = SearchHit(
        id="a",
        url="https://docs.example/a",
        trail=["Block List", "Setup"],
        text=f"Block List › Setup\n\n{long_body}",
        score=0.1,
    )

    text = snippet(hit)

    assert not text.startswith("Block List")
    assert text.endswith("…")
    assert len(text) <= SNIPPET_CHARS + 1


async def test_docs_info_counts_pages_and_chunks(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession]
) -> None:
    response = await client.get("/docs/info")

    assert response.json() == {
        "name": "Umbraco CMS 17",
        "commit": UMBRACO_CMS_17.commit,
        "pages": 4,
        "chunks": 4,
    }
