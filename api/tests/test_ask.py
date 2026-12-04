# Tests: the ask endpoint
# POST /ask runs search, then a fake Claude, end to end: the answer comes back with the sources that were sent (marked when
# cited), the model, the prompt version and the cost; no matching chunks means "I couldn't find this" without calling Claude;
# a refusal or an answer cut off at the length limit comes back with a note; a made-up citation is removed with a note;
# each "I don't know" check gives its reason and closest pages (junk question before search, low rerank scores without
# Claude, Claude's fixed sentence, an answer with no valid citation); Claude's off-topic sentence is a short refusal with
# no links; a question over 1,000 characters is rejected; a missing key, a Claude error or a reached budget give a clear 503
# instead of a crash. Voyage is left out, so search runs on keywords with a note.

from collections.abc import AsyncIterator
from decimal import Decimal

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.answer import CUT_OFF, REFUSED
from app.answer.dont_know import DONT_KNOW_WITH_LINKS, JUNK_MESSAGE
from app.answer.prompt import ANSWER_MODEL, NOT_COVERED, OFF_TOPIC, PROMPT_VERSION
from app.main import MAX_QUESTION_CHARS, app, get_claude, get_voyage
from app.voyage import VoyageClient
from tests.fake_claude import FakeClaude, swap_claude
from tests.fake_voyage import RerankVoyage

pytestmark = pytest.mark.anyio


async def test_ask_answers_from_the_sources_with_citations(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], use_claude: FakeClaude
) -> None:
    response = await client.post("/ask", json={"question": "How do I create a Block List?"})

    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Create a Block List Data Type [1], then add blocks [2]."
    assert (body["model"], body["prompt_version"]) == (ANSWER_MODEL, PROMPT_VERSION)
    assert [source["number"] for source in body["sources"]] == list(
        range(1, len(body["sources"]) + 1)
    )
    assert [source["cited"] for source in body["sources"]][:3] == [True, True, False]
    assert body["sources"][0]["id"].startswith("block-list.md")
    assert body["usage"]["cost_usd"] == pytest.approx(0.0002)
    assert any("Keyword results only" in note for note in body["notes"])
    sent = use_claude.requests[0]["messages"][0]["content"]
    assert sent.count("<source ") == len(body["sources"])
    assert "<question>\nHow do I create a Block List?\n</question>" in sent


async def test_no_matching_chunks_means_not_covered_without_calling_claude(
    client: AsyncClient, chunks: async_sessionmaker[AsyncSession], use_claude: FakeClaude
) -> None:
    response = await client.post("/ask", json={"question": "How do I bake sourdough bread?"})

    body = response.json()
    assert response.status_code == 200
    assert body["answer"].startswith(NOT_COVERED)
    assert body["dont_know"] == "below_threshold"
    assert body["sources"] == []
    assert body["model"] is None
    assert use_claude.requests == []


@pytest.mark.parametrize(("stop_reason", "note"), [("refusal", REFUSED), ("max_tokens", CUT_OFF)])
async def test_a_refusal_or_a_cut_off_answer_comes_back_with_a_note(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    stop_reason: str,
    note: str,
) -> None:
    swap_claude(FakeClaude(stop_reason=stop_reason), database)

    response = await client.post("/ask", json={"question": "Create a Block List"})

    body = response.json()
    assert response.status_code == 200
    assert note in body["notes"]


async def test_a_claude_error_returns_a_clear_message(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    swap_claude(FakeClaude(status=529), database)

    response = await client.post("/ask", json={"question": "Create a Block List"})

    assert response.status_code == 503
    assert "Claude didn't answer" in response.json()["detail"]


async def test_a_reached_budget_returns_a_clear_message(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude()
    swap_claude(fake, database, budget=Decimal(0))

    response = await client.post("/ask", json={"question": "Create a Block List"})

    assert response.status_code == 503
    assert "budget reached" in response.json()["detail"]
    assert fake.requests == []


async def test_a_missing_key_returns_a_clear_message(
    client: AsyncClient, database: async_sessionmaker[AsyncSession]
) -> None:
    async def no_claude() -> None:
        return None

    app.dependency_overrides[get_claude] = no_claude

    response = await client.post("/ask", json={"question": "Create a Block List"})

    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


async def test_an_empty_question_is_refused(
    client: AsyncClient, database: async_sessionmaker[AsyncSession]
) -> None:
    response = await client.post("/ask", json={"question": "   "})

    assert response.status_code == 422


async def test_a_made_up_citation_is_removed_with_a_note(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    swap_claude(FakeClaude(text="Create a Block List [1]. Then restart the site [9]."), database)

    response = await client.post("/ask", json={"question": "Create a Block List"})

    body = response.json()
    assert body["answer"] == "Create a Block List [1]. Then restart the site."
    assert "Removed citations to sources that weren't sent: [9]." in body["notes"]
    assert body["sources"][0]["cited"]
    assert body["sources"][0]["url"] == f"https://docs.example/{body['sources'][0]['id']}"
    assert body["dont_know"] is None


async def test_a_junk_question_is_refused_before_search(
    client: AsyncClient,
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_search(*_args: object) -> None:
        raise AssertionError("A junk question reached search.")

    monkeypatch.setattr("app.answer.answer.search", no_search)

    response = await client.post("/ask", json={"question": "???"})

    body = response.json()
    assert response.status_code == 200
    assert (body["answer"], body["dont_know"]) == (JUNK_MESSAGE, "junk_question")
    assert use_claude.requests == []


async def test_low_rerank_scores_skip_claude(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    rerank = RerankVoyage({})

    async def low_scores() -> AsyncIterator[VoyageClient]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(rerank.handle)) as http:
            yield VoyageClient(http, "pa-test-key", database, 1_000_000, max_retries=0)

    app.dependency_overrides[get_voyage] = low_scores

    response = await client.post("/ask", json={"question": "How do I create a Block List?"})

    body = response.json()
    assert body["dont_know"] == "below_threshold"
    assert body["answer"] == DONT_KNOW_WITH_LINKS
    assert body["closest"][0]["url"].startswith("https://docs.example/block-")
    assert len(rerank.requests) == 1
    assert use_claude.requests == []


async def test_the_models_fixed_phrase_is_shown_as_i_dont_know(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude(text=NOT_COVERED)
    swap_claude(fake, database)

    response = await client.post("/ask", json={"question": "Create a Block List"})

    body = response.json()
    assert body["dont_know"] == "model_said_not_covered"
    assert body["answer"] == DONT_KNOW_WITH_LINKS
    assert body["closest"]
    assert body["usage"]["output_tokens"] == 200
    assert len(fake.requests) == 1


async def test_an_answer_without_citations_is_replaced(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    swap_claude(FakeClaude(text="Create a Block List in the backoffice."), database)

    response = await client.post("/ask", json={"question": "Create a Block List"})

    body = response.json()
    assert body["dont_know"] == "no_citation"
    assert body["answer"] == DONT_KNOW_WITH_LINKS
    assert "backoffice" not in body["answer"]
    assert not any(source["cited"] for source in body["sources"])


async def test_the_off_topic_sentence_is_a_short_refusal(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
) -> None:
    swap_claude(FakeClaude(text=OFF_TOPIC), database)

    response = await client.post("/ask", json={"question": "Create a Block List poem"})

    body = response.json()
    assert (body["answer"], body["dont_know"]) == (OFF_TOPIC, "off_topic")
    assert body["closest"] == []


async def test_a_too_long_question_is_rejected(
    client: AsyncClient, database: async_sessionmaker[AsyncSession], use_claude: FakeClaude
) -> None:
    response = await client.post("/ask", json={"question": "a" * (MAX_QUESTION_CHARS + 1)})

    assert response.status_code == 422
    assert use_claude.requests == []
