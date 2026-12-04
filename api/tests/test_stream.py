# Tests: streaming answers
# POST /ask/stream sends Server-Sent Events in order: sources first, then the answer text in pieces, then done with the
# checked answer (a made-up citation removed, an uncited answer replaced by "I don't know"); junk questions skip Claude and
# go straight from sources to done; an error mid-stream or a reached budget sends an error event instead of done; a missing
# key is a 503 before the stream starts; and a stream stopped early is logged as cancelled with its reservation kept.

import json
from decimal import Decimal
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.answer import answer_request
from app.answer.dont_know import DONT_KNOW_WITH_LINKS, JUNK_MESSAGE
from app.main import app, get_claude
from app.search.hybrid import SearchHit
from app.tables import ClaudeCall
from tests.fake_claude import FakeClaude, swap_claude

pytestmark = pytest.mark.anyio

QUESTION = {"question": "How do I create a Block List?"}


def read_events(body: str) -> list[tuple[str, Any]]:
    events = []
    for block in body.split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if line and not line.startswith(":")
        )
        if "event" in fields:
            events.append((fields["event"], json.loads(fields.get("data", "null"))))
    return events


async def stream(client: AsyncClient, question: dict[str, str] = QUESTION) -> list[tuple[str, Any]]:
    response = await client.post("/ask/stream", json=question)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return read_events(response.text)


async def only_call(database: async_sessionmaker[AsyncSession]) -> ClaudeCall:
    async with database() as session:
        return (await session.scalars(select(ClaudeCall))).one()


async def test_events_come_in_order_sources_deltas_done(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    text = "Create a Block List Data Type [1], then add blocks [2]. Restart the site [9]."
    swap_claude(FakeClaude(text=text), database)

    events = await stream(client)

    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert names[-1] == "done"
    assert set(names[1:-1]) == {"delta"}
    assert len(names) > 3
    assert "".join(data["text"] for name, data in events if name == "delta") == text
    sources = events[0][1]["sources"]
    assert sources[0]["id"].startswith("block-list.md")
    assert not any(source["cited"] for source in sources)
    done = events[-1][1]
    assert (
        done["answer"]
        == "Create a Block List Data Type [1], then add blocks [2]. Restart the site."
    )
    assert [source["cited"] for source in done["sources"]][:3] == [True, True, False]
    assert "Removed citations to sources that weren't sent: [9]." in done["notes"]
    assert done["usage"]["output_tokens"] == 200
    assert done["question"] == QUESTION["question"]


async def test_an_uncited_streamed_answer_is_replaced_in_done(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    swap_claude(FakeClaude(text="Create it in the backoffice."), database)

    events = await stream(client)

    done = events[-1][1]
    assert (done["answer"], done["dont_know"]) == (DONT_KNOW_WITH_LINKS, "no_citation")


async def test_a_junk_question_goes_straight_to_done(
    client: AsyncClient, database: async_sessionmaker[AsyncSession], use_claude: FakeClaude
) -> None:
    events = await stream(client, {"question": "???"})

    assert [name for name, _ in events] == ["sources", "done"]
    assert (events[1][1]["answer"], events[1][1]["dont_know"]) == (JUNK_MESSAGE, "junk_question")
    assert use_claude.requests == []


async def test_an_error_mid_stream_sends_an_error_event(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    swap_claude(FakeClaude(error_after_pieces=2), database)

    events = await stream(client)

    assert [name for name, _ in events] == ["sources", "delta", "delta", "error"]
    assert "Claude didn't answer" in events[-1][1]["detail"]
    call = await only_call(database)
    assert call.status == "unknown"
    assert call.cost_usd == call.reserved_usd


async def test_a_reached_budget_sends_an_error_event(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude()
    swap_claude(fake, database, budget=Decimal(0))

    events = await stream(client)

    assert [name for name, _ in events] == ["sources", "error"]
    assert "budget reached" in events[-1][1]["detail"]
    assert fake.requests == []


async def test_a_missing_key_is_a_503_before_streaming(
    client: AsyncClient, database: async_sessionmaker[AsyncSession]
) -> None:
    async def no_claude() -> None:
        return None

    app.dependency_overrides[get_claude] = no_claude

    response = await client.post("/ask/stream", json=QUESTION)

    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


async def test_stopping_early_cancels_the_call_and_keeps_the_reservation(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude(text="A long answer that arrives in many small pieces [1].")
    hit = SearchHit(id="a", url="https://docs.example/a", trail=["A"], text="A", score=0.1)
    pieces = fake.client(database).stream(**answer_request("Question?", [hit]))

    first = await anext(pieces)
    await pieces.aclose()

    assert first == "A long a"
    call = await only_call(database)
    assert call.status == "cancelled"
    assert call.cost_usd == call.reserved_usd > 0
