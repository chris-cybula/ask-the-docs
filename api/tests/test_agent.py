# Tests: agent mode
# A scripted fake Claude calls the search_docs tool, then answers; search runs on keywords (no Voyage) over the test chunks.
# Chunks from every search are numbered in one list and cited across searches; a chunk found twice keeps its number; the
# tool, its "auto" choice and the question-only message are sent; Claude's thinking blocks go back unchanged with the tool
# results; the loop stops at 4 searches, answering extra tool calls
# with "limit reached" and switching tools off for the last call; citations are still checked (a made-up one is removed);
# nothing found ends in "I don't know", pointing at the closest pages below the threshold; a junk question never reaches Claude; cost and tokens are the totals of every call;
# POST /ask/agent answers end to end, saves the answer as "ask-agent", and a reached budget gives a clear 503.

from decimal import Decimal
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.agent import LIMIT_REACHED, MAX_SEARCHES, NOTHING_FOUND, answer_with_agent
from app.answer.answer import Answer
from app.answer.prompt import NOT_COVERED
from app.tables import StoredAnswer
from app.voyage import VoyageClient
from tests.fake_claude import ScriptedClaude, search_call, swap_claude, text_block
from tests.fake_voyage import RerankVoyage

pytestmark = pytest.mark.anyio


async def ask(
    fake: ScriptedClaude, chunks: async_sessionmaker[AsyncSession], question: str
) -> Answer:
    async with chunks() as session:
        return await answer_with_agent(session, None, fake.client(chunks), question)


def tool_results(request: dict[str, Any]) -> list[str]:
    return [block["content"] for block in request["messages"][-1]["content"]]


async def test_chunks_from_every_search_are_numbered_once_and_cited(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude(
        [
            [search_call("backoffice", "call_1")],
            [search_call("media library", "call_2")],
            [
                text_block(
                    "Create a Block List Data Type [1]. Upload media files to the library [2]."
                )
            ],
        ]
    )

    answer = await ask(fake, chunks, "How do I create a Block List and upload media?")

    assert [source.id for source in answer.sources] == ["block-list.md:1", "media.md:1"]
    assert [source.cited for source in answer.sources] == [True, True]
    assert answer.dont_know is None
    assert '<source id="2"' in tool_results(fake.requests[2])[0]
    assert answer.notes[-1] == 'Agent mode, 2 searches: "backoffice"; "media library".'
    assert answer.usage is not None
    assert answer.usage.cost_usd == pytest.approx(0.0006)
    assert answer.usage.input_tokens == 3000


async def test_the_tool_and_only_the_question_are_sent(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude([[text_block(NOT_COVERED)]])

    await ask(fake, chunks, "How do I upload media?")

    first = fake.requests[0]
    assert [tool["name"] for tool in first["tools"]] == ["search_docs"]
    assert first["tool_choice"] == {"type": "auto"}
    assert first["messages"] == [
        {"role": "user", "content": "<question>\nHow do I upload media?\n</question>"}
    ]


async def test_thinking_blocks_go_back_unchanged_with_the_tool_results(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    thinking = {"type": "thinking", "thinking": "", "signature": "signature_1"}
    redacted = {"type": "redacted_thinking", "data": "encrypted_1"}
    fake = ScriptedClaude(
        [
            [thinking, redacted, search_call("media library", "call_1")],
            [text_block("Upload media files to the media library [1].")],
        ]
    )

    await ask(fake, chunks, "How do I upload media?")

    assert fake.requests[1]["messages"][1] == {
        "role": "assistant",
        "content": [thinking, redacted, search_call("media library", "call_1")],
    }


async def test_a_chunk_found_twice_keeps_its_number(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude(
        [
            [search_call("media library", "call_1")],
            [search_call("upload media files library", "call_2")],
            [text_block("Upload media files to the media library [1].")],
        ]
    )

    answer = await ask(fake, chunks, "How do I upload media?")

    assert [source.id for source in answer.sources] == ["media.md:1"]
    assert '<source id="1"' in tool_results(fake.requests[2])[0]


async def test_the_loop_stops_at_the_search_limit(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude(
        [
            [search_call("media library", "call_1"), search_call("Data Type", "call_2")],
            [search_call("Block Grid layout", "call_3"), search_call("Element Types", "call_4")],
            [text_block("Upload media files [1].")],
        ]
    )

    answer = await ask(fake, chunks, "Tell me about blocks and media")

    assert len(fake.requests) == 3
    assert MAX_SEARCHES == 4
    assert tool_results(fake.requests[2])[1].endswith(LIMIT_REACHED)
    assert fake.requests[2]["tool_choice"] == {"type": "none"}
    assert "(the limit)" in answer.notes[-1]


async def test_extra_tool_calls_past_the_limit_get_limit_reached(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude(
        [
            [
                search_call("media library", "call_1"),
                search_call("Data Type", "call_2"),
                search_call("Block Grid layout", "call_3"),
            ],
            [search_call("Element Types", "call_4"), search_call("one too many", "call_5")],
            [text_block("Upload media files [1].")],
        ]
    )

    await ask(fake, chunks, "Tell me about blocks and media")

    assert tool_results(fake.requests[2])[1] == LIMIT_REACHED
    assert "one too many" not in str(fake.requests[2]["messages"][-1])


async def test_a_made_up_citation_is_still_removed(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude(
        [
            [search_call("media library", "call_1")],
            [text_block("Upload media files [1], then publish them [7].")],
        ]
    )

    answer = await ask(fake, chunks, "How do I upload media?")

    assert answer.answer == "Upload media files [1], then publish them."
    assert any("7" in note for note in answer.notes)


async def test_nothing_found_ends_in_dont_know(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude([[search_call("sourdough bread", "call_1")], [text_block(NOT_COVERED)]])

    answer = await ask(fake, chunks, "How do I bake sourdough bread?")

    assert tool_results(fake.requests[1]) == [NOTHING_FOUND]
    assert answer.dont_know == "model_said_not_covered"
    assert answer.sources == []


async def test_nothing_above_the_threshold_points_at_the_closest_pages(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude([[search_call("media library", "call_1")], [text_block(NOT_COVERED)]])
    rerank = RerankVoyage({"Media › Upload\n\nUpload media files to the media library.": 0.3})

    async with httpx.AsyncClient(transport=httpx.MockTransport(rerank.handle)) as http:
        voyage = VoyageClient(http, "pa-test-key", chunks, 1_000_000, retry_delay=0, max_retries=0)
        async with chunks() as session:
            answer = await answer_with_agent(
                session, voyage, fake.client(chunks), "How do I upload media?"
            )

    assert tool_results(fake.requests[1]) == [NOTHING_FOUND]
    assert answer.dont_know == "model_said_not_covered"
    assert answer.closest[0].id == "media.md:1"
    assert "came closest" in answer.answer


async def test_a_junk_question_never_reaches_claude(
    chunks: async_sessionmaker[AsyncSession],
) -> None:
    fake = ScriptedClaude([[text_block("unused")]])

    answer = await ask(fake, chunks, "n")

    assert answer.dont_know == "junk_question"
    assert fake.requests == []


async def test_the_agent_endpoint_answers_and_saves_the_answer(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession]
) -> None:
    fake = ScriptedClaude(
        [[search_call("media library", "call_1")], [text_block("Upload media files [1].")]]
    )
    swap_claude(fake, chunks)

    response = await client.post("/ask/agent", json={"question": "How do I upload media?"})

    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Upload media files [1]."
    async with chunks() as session:
        saved = await session.scalar(select(StoredAnswer).where(StoredAnswer.id == body["id"]))
    assert saved is not None
    assert saved.endpoint == "ask-agent"


async def test_a_reached_budget_gives_a_clear_503(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession]
) -> None:
    fake = ScriptedClaude([[text_block("unused")]])
    swap_claude(fake, chunks, budget=Decimal(0))

    response = await client.post("/ask/agent", json={"question": "How do I upload media?"})

    assert response.status_code == 503
    assert "budget reached" in response.json()["detail"]
    assert fake.requests == []
