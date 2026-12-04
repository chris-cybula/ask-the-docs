# Tests: Voyage AI client and token budget
# Vectors come back in input order, 429 and 5xx are retried with backoff, other errors stop with Voyage's message, each call is
# logged, answered calls count Voyage's tokens, failed calls count 0, calls that may have reached Voyage keep their reservation,
# a call that would pass the budget is refused before anything is sent, and requests are paced to the free tier's 3 requests and
# 10K tokens a minute.

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.tables import VoyageCall
from app.voyage import (
    EMBEDDING_MODEL,
    FREE_TIER_REQUESTS_PER_MINUTE,
    FREE_TIER_TOKENS_PER_MINUTE,
    VOYAGE_FREE_TOKENS,
    Pacer,
    VoyageBudgetError,
    VoyageClient,
    VoyageError,
    tokens_used,
    worst_case_tokens,
)
from tests.fake_voyage import FakeVoyage, fake_vector

pytestmark = pytest.mark.anyio

KEY = "pa-test-key"


class Waits:
    def __init__(self) -> None:
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def client_for(
    voyage: FakeVoyage,
    http: httpx.AsyncClient,
    database: async_sessionmaker[AsyncSession],
    budget: int = VOYAGE_FREE_TOKENS,
    waits: Waits | None = None,
) -> VoyageClient:
    return VoyageClient(http, KEY, database, budget, retry_delay=1, sleep=waits or Waits())


async def calls(database: async_sessionmaker[AsyncSession]) -> list[VoyageCall]:
    async with database() as session:
        return list((await session.scalars(select(VoyageCall).order_by(VoyageCall.id))).all())


def test_the_default_budget_is_the_free_allowance() -> None:
    assert Settings.model_fields["voyage_token_budget"].default == VOYAGE_FREE_TOKENS == 200_000_000


def test_the_worst_case_is_one_token_per_character() -> None:
    assert worst_case_tokens(["abcd", "", "xy"]) == 7


async def test_vectors_come_back_in_input_order(database: async_sessionmaker[AsyncSession]) -> None:
    voyage = FakeVoyage()

    async with voyage.client() as http:
        result = await client_for(voyage, http, database).embed(
            ["first", "second"], "query", "search"
        )

    assert result.vectors == [fake_vector("first"), fake_vector("second")]
    assert voyage.requests[0]["input_type"] == "query"
    assert voyage.requests[0]["model"] == EMBEDDING_MODEL


async def test_an_answered_call_counts_voyages_tokens(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage()

    async with voyage.client() as http:
        result = await client_for(voyage, http, database).embed(
            ["a" * 40], "document", "embed-docs"
        )

    [call] = await calls(database)
    assert (call.status, call.purpose, call.texts) == ("answered", "embed-docs", 1)
    assert call.reserved_tokens == 40
    assert call.tokens == result.tokens == 10
    assert call.finished_at is not None


async def test_rate_limits_and_server_errors_are_retried_with_backoff(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage(failures=[429, 503, 429])
    waits = Waits()

    async with voyage.client() as http:
        result = await client_for(voyage, http, database, waits=waits).embed(
            ["one"], "document", "test"
        )

    assert len(result.vectors) == 1
    assert waits.seconds == [1, 2, 4]
    [call] = await calls(database)
    assert call.status == "answered"


async def test_a_bad_request_stops_and_counts_nothing(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage(failures=[400])

    async with voyage.client() as http:
        with pytest.raises(VoyageError, match="400: fake error 400"):
            await client_for(voyage, http, database).embed(["one"], "document", "test")

    [call] = await calls(database)
    assert (call.status, call.tokens) == ("failed", 0)
    assert call.error is not None


async def test_a_call_that_may_have_reached_voyage_keeps_its_reservation(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage(failures=[httpx.ReadTimeout] * 9)

    async with voyage.client() as http:
        with pytest.raises(VoyageError, match="couldn't be reached"):
            await client_for(voyage, http, database).embed(["abcdef"], "document", "test")

    [call] = await calls(database)
    assert (call.status, call.tokens) == ("unknown", 6)


async def test_a_call_that_never_connected_counts_nothing(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage(failures=[httpx.ConnectError] * 9)

    async with voyage.client() as http:
        with pytest.raises(VoyageError):
            await client_for(voyage, http, database).embed(["abcdef"], "document", "test")

    [call] = await calls(database)
    assert (call.status, call.tokens) == ("failed", 0)


async def test_a_retry_after_a_timeout_also_counts_the_timed_out_attempt(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage(failures=[httpx.ReadTimeout])

    async with voyage.client() as http:
        result = await client_for(voyage, http, database).embed(["a" * 40], "document", "test")

    [call] = await calls(database)
    assert call.tokens == result.tokens + 40


async def test_a_call_past_the_budget_is_refused_before_sending(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage()

    async with voyage.client() as http:
        client = client_for(voyage, http, database, budget=50)
        await client.embed(["a" * 40], "document", "test")
        with pytest.raises(VoyageBudgetError, match="Nothing was sent"):
            await client.embed(["b" * 41], "document", "test")

    assert voyage.calls == 1
    assert len(await calls(database)) == 1


async def test_the_budget_counts_every_call_ever_made(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage()

    async with voyage.client() as http:
        client = client_for(voyage, http, database)
        await client.embed(["a" * 40], "document", "test")
        await client.embed(["b" * 80], "query", "test")

    async with database() as session:
        assert await tokens_used(session) == 30


async def test_check_budget_refuses_a_run_that_would_not_fit(
    database: async_sessionmaker[AsyncSession],
) -> None:
    voyage = FakeVoyage()

    async with voyage.client() as http:
        client = client_for(voyage, http, database, budget=100)
        assert await client.check_budget(100) == 0
        with pytest.raises(VoyageBudgetError):
            await client.check_budget(101)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


def test_the_default_rate_limits_are_the_free_tier() -> None:
    fields = Settings.model_fields
    assert fields["voyage_requests_per_minute"].default == FREE_TIER_REQUESTS_PER_MINUTE == 3
    assert fields["voyage_tokens_per_minute"].default == FREE_TIER_TOKENS_PER_MINUTE == 10_000


async def test_the_pacer_sends_at_most_three_requests_a_minute() -> None:
    clock = FakeClock()
    pacer = Pacer(3, 10_000, clock=clock, sleep=clock.sleep)

    for _ in range(4):
        await pacer.wait(100)

    assert clock.waits == [60.5]


async def test_the_pacer_keeps_tokens_under_the_minute_limit() -> None:
    clock = FakeClock()
    pacer = Pacer(3, 10_000, clock=clock, sleep=clock.sleep)

    await pacer.wait(6_000)
    await pacer.wait(6_000)

    assert clock.waits == [60.5]


async def test_the_pacer_lets_a_single_big_request_through() -> None:
    clock = FakeClock()
    pacer = Pacer(3, 10_000, clock=clock, sleep=clock.sleep)

    await pacer.wait(12_000)

    assert clock.waits == []


async def test_the_pacer_uses_voyages_real_count() -> None:
    clock = FakeClock()
    pacer = Pacer(3, 10_000, clock=clock, sleep=clock.sleep)

    await pacer.wait(9_000)
    pacer.correct_last(3_000)
    await pacer.wait(6_000)

    assert clock.waits == []


async def test_every_attempt_waits_for_the_pacer(
    database: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    pacer = Pacer(1, 10_000, clock=clock, sleep=clock.sleep)
    voyage = FakeVoyage(failures=[429])

    async with voyage.client() as http:
        client = VoyageClient(
            http, KEY, database, VOYAGE_FREE_TOKENS, pacer=pacer, retry_delay=0, sleep=clock.sleep
        )
        await client.embed(["one"], "document", "test")

    assert voyage.calls == 2
    assert clock.waits[-1] == 60.5
