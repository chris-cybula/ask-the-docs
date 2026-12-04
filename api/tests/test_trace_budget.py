# Tests: the Langfuse unit budget
# Each traced question reserves 8 units in this period's row, and an agent-mode question 23, room for the trace, each of its
# searches' four steps and every Claude turn; the cap is never passed, even by questions arriving at the
# same time; a new period starts from zero; the period can start on Langfuse's billing day (the 16th), so one Langfuse
# period gets the cap once even across two calendar months; the sample rate skips questions without reserving anything;
# the default cap stays below Langfuse's free 50,000 units; and reaching the cap is logged once per period.

import asyncio
import logging
from datetime import date

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.agent import MAX_SEARCHES
from app.config import Settings
from app.tables import LangfuseUsage
from app.tracing.budget import (
    AGENT_UNITS_PER_TRACE,
    FREE_UNITS_PER_MONTH,
    UNITS_PER_TRACE,
    TraceBudget,
    period_start,
)

pytestmark = pytest.mark.anyio

NOVEMBER = date(2026, 11, 30)


def budget(
    database: async_sessionmaker[AsyncSession],
    units: int = 100,
    sample_rate: float = 1.0,
    draw: float = 0.5,
    today: date = NOVEMBER,
    start_day: int = 1,
) -> TraceBudget:
    return TraceBudget(
        database, units, sample_rate, start_day, draw=lambda: draw, today=lambda: today
    )


async def used(database: async_sessionmaker[AsyncSession]) -> dict[date, int]:
    async with database() as session:
        rows = (await session.scalars(select(LangfuseUsage))).all()
    return {row.month: row.units for row in rows}


async def test_each_trace_reserves_its_units_in_this_months_row(
    database: async_sessionmaker[AsyncSession],
) -> None:
    guard = budget(database)

    assert await guard.allow()
    assert await guard.allow()

    assert await used(database) == {date(2026, 11, 1): 2 * UNITS_PER_TRACE}


async def test_an_agent_trace_reserves_room_for_every_search_and_turn(
    database: async_sessionmaker[AsyncSession],
) -> None:
    assert await budget(database).allow(AGENT_UNITS_PER_TRACE)

    assert await used(database) == {date(2026, 11, 1): AGENT_UNITS_PER_TRACE}
    assert AGENT_UNITS_PER_TRACE > 1 + MAX_SEARCHES * 4 + (MAX_SEARCHES + 1)


async def test_the_cap_is_never_passed(database: async_sessionmaker[AsyncSession]) -> None:
    guard = budget(database, units=3 * UNITS_PER_TRACE + 5)

    allowed = [await guard.allow() for _ in range(5)]

    assert allowed == [True, True, True, False, False]
    assert await used(database) == {date(2026, 11, 1): 3 * UNITS_PER_TRACE}


async def test_questions_at_the_same_time_cant_overshoot(
    database: async_sessionmaker[AsyncSession],
) -> None:
    guard = budget(database, units=4 * UNITS_PER_TRACE)

    allowed = await asyncio.gather(*(guard.allow() for _ in range(10)))

    assert allowed.count(True) == 4
    assert await used(database) == {date(2026, 11, 1): 4 * UNITS_PER_TRACE}


async def test_a_new_month_starts_from_zero(database: async_sessionmaker[AsyncSession]) -> None:
    assert await budget(database, units=UNITS_PER_TRACE).allow()
    assert not await budget(database, units=UNITS_PER_TRACE).allow()

    assert await budget(database, units=UNITS_PER_TRACE, today=date(2026, 12, 1)).allow()


@pytest.mark.parametrize(
    ("day", "start"),
    [
        (date(2026, 11, 30), date(2026, 11, 16)),
        (date(2026, 11, 16), date(2026, 11, 16)),
        (date(2026, 12, 15), date(2026, 11, 16)),
        (date(2026, 12, 16), date(2026, 12, 16)),
        (date(2027, 1, 3), date(2026, 12, 16)),
    ],
)
def test_the_period_follows_langfuses_billing_day(day: date, start: date) -> None:
    assert period_start(day, 16) == start


async def test_one_langfuse_period_gets_the_cap_once_across_two_months(
    database: async_sessionmaker[AsyncSession],
) -> None:
    late_november = budget(database, units=UNITS_PER_TRACE, today=date(2026, 11, 30), start_day=16)
    early_december = budget(database, units=UNITS_PER_TRACE, today=date(2026, 12, 2), start_day=16)
    next_period = budget(database, units=UNITS_PER_TRACE, today=date(2026, 12, 16), start_day=16)

    assert await late_november.allow()
    assert not await early_december.allow()
    assert await next_period.allow()
    assert await used(database) == {
        date(2026, 11, 16): UNITS_PER_TRACE,
        date(2026, 12, 16): UNITS_PER_TRACE,
    }


async def test_the_sample_rate_skips_without_reserving(
    database: async_sessionmaker[AsyncSession],
) -> None:
    assert not await budget(database, sample_rate=0.1, draw=0.5).allow()
    assert not await budget(database, sample_rate=0.0, draw=0.0).allow()
    assert await used(database) == {}

    assert await budget(database, sample_rate=0.1, draw=0.05).allow()


async def test_reaching_the_cap_is_logged_once_per_month(
    database: async_sessionmaker[AsyncSession], caplog: pytest.LogCaptureFixture
) -> None:
    guard = budget(database, units=0)

    with caplog.at_level(logging.WARNING, logger="app.tracing.budget"):
        for _ in range(3):
            assert not await guard.allow()

    warnings = [record for record in caplog.records if "cap" in record.getMessage()]
    assert len(warnings) == 1
    assert "01 November 2026" in warnings[0].getMessage()


def test_the_default_cap_stays_below_the_free_plan() -> None:
    assert Settings.model_fields["langfuse_monthly_units"].default < FREE_UNITS_PER_MONTH
    assert Settings.model_fields["langfuse_sample_rate"].default == 1.0
