# Tests: the Claude client and its monthly budget
# Each call is logged in claude_calls with its model, prompt version, tokens and real cost; the request sends the model,
# max_tokens, the cached system prompt and the effort, and never any tools; a call whose worst case would pass the monthly budget is refused
# before anything is sent, and spending from earlier months doesn't count; an error answer costs nothing, while a dropped
# connection keeps the reservation because it may have reached Claude.

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.prompt import ANSWER_MODEL, PROMPT_VERSION, system_blocks
from app.claude import ClaudeBudgetError, ClaudeClient, ClaudeError, ClaudeReply, month_start
from app.tables import ClaudeCall
from tests.fake_claude import FakeClaude

pytestmark = pytest.mark.anyio


async def ask(claude: ClaudeClient, max_tokens: int = 1024) -> ClaudeReply:
    return await claude.create(
        purpose="answer",
        model=ANSWER_MODEL,
        prompt_version=PROMPT_VERSION,
        system=system_blocks(),
        messages=[{"role": "user", "content": "<sources></sources>\n\n<question>Hi</question>"}],
        max_tokens=max_tokens,
    )


async def only_call(database: async_sessionmaker[AsyncSession]) -> ClaudeCall:
    async with database() as session:
        return (await session.scalars(select(ClaudeCall))).one()


async def test_the_answer_records_the_prompt_version_and_model(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude(input_tokens=1000, output_tokens=200)

    reply = await ask(fake.client(database))

    call = await only_call(database)
    assert (call.model, call.prompt_version, call.status, call.stop_reason) == (
        ANSWER_MODEL,
        PROMPT_VERSION,
        "answered",
        "end_turn",
    )
    assert (call.input_tokens, call.output_tokens) == (1000, 200)
    assert call.cost_usd == Decimal("0.000200")
    assert (reply.model, reply.prompt_version, reply.call_id) == (
        ANSWER_MODEL,
        PROMPT_VERSION,
        call.id,
    )


async def test_the_request_sends_the_model_limit_cached_prompt_and_effort(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude()

    await ask(fake.client(database), max_tokens=800)

    sent = fake.requests[0]
    assert sent["model"] == ANSWER_MODEL
    assert sent["max_tokens"] == 800
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["output_config"] == {"effort": "low"}
    assert "temperature" not in sent
    assert "tools" not in sent


async def test_a_call_over_the_monthly_budget_is_refused_before_sending(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude()

    with pytest.raises(ClaudeBudgetError, match="Nothing was sent"):
        await ask(fake.client(database, budget=Decimal("0.0001")))

    assert fake.requests == []


async def test_earlier_months_dont_count(database: async_sessionmaker[AsyncSession]) -> None:
    async with database.begin() as session:
        session.add(
            ClaudeCall(
                purpose="answer",
                model=ANSWER_MODEL,
                prompt_version=PROMPT_VERSION,
                status="answered",
                reserved_usd=Decimal(9),
                cost_usd=Decimal(9),
                input_tokens=0,
                output_tokens=0,
                cache_write_tokens=0,
                cache_read_tokens=0,
                created_at=month_start(datetime.now(UTC)) - timedelta(days=1),
            )
        )
    fake = FakeClaude()

    await ask(fake.client(database, budget=Decimal(1)))

    assert len(fake.requests) == 1


async def test_a_claude_error_costs_nothing(database: async_sessionmaker[AsyncSession]) -> None:
    fake = FakeClaude(status=500)

    with pytest.raises(ClaudeError, match="Claude answered 500"):
        await ask(fake.client(database))

    call = await only_call(database)
    assert (call.status, call.cost_usd) == ("failed", Decimal(0))
    assert call.error is not None


async def test_a_dropped_connection_keeps_the_reservation(
    database: async_sessionmaker[AsyncSession],
) -> None:
    fake = FakeClaude(drop_connection=True)

    with pytest.raises(ClaudeError, match="didn't answer") as raised:
        await ask(fake.client(database))

    assert raised.value.maybe_billed
    call = await only_call(database)
    assert call.status == "unknown"
    assert call.cost_usd == call.reserved_usd > 0


async def test_an_unknown_model_is_refused(database: async_sessionmaker[AsyncSession]) -> None:
    fake = FakeClaude()

    with pytest.raises(ClaudeError, match="No price"):
        await fake.client(database).create(
            purpose="answer",
            model="claude-unknown",
            prompt_version=PROMPT_VERSION,
            system=system_blocks(),
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=10,
        )

    assert fake.requests == []
