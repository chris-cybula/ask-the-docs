# Langfuse unit budget
# Langfuse's free plan includes 50,000 units a month, where every trace, span and generation is one unit, and it has no card
# on file, so it can't bill; the cap is there so tracing never runs into the limit. Before a question is traced, allow()
# first applies the sample rate (1.0 traces every question, 0.1 about one in ten), then reserves the most units one question's
# trace can use (8: the trace plus keyword, vector, hybrid, rerank, answer and the Claude generation, with one to spare; 23
# for agent mode: the trace, keyword, vector, hybrid and rerank for each of its 4 searches and up to 5 Claude turns, with one
# to spare) in langfuse_usage for the current billing period. The reservation is a single Postgres statement that only adds the units
# while the period stays under the cap (default 40,000, a fifth below the free 50,000), so parallel questions can't overshoot.
# Langfuse's billing period starts on the day of the month the organisation was created (shown under Usage & Billing), not
# on the 1st, so the period here starts on LANGFUSE_PERIOD_START_DAY (UTC); otherwise two calendar months could each use the
# full cap inside one Langfuse period. Each period's row is keyed by its start date.
# When the cap is reached, questions are still answered, just not traced, with one warning in the log per period.

import logging
import random
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.tables import LangfuseUsage

UNITS_PER_TRACE = 8

AGENT_UNITS_PER_TRACE = 23

FREE_UNITS_PER_MONTH = 50_000

Draw = Callable[[], float]

Today = Callable[[], date]

SYSTEM_RANDOM = random.SystemRandom()

logger = logging.getLogger(__name__)


def utc_today() -> date:
    return datetime.now(UTC).date()


def period_start(day: date, start_day: int = 1) -> date:
    if day.day >= start_day:
        return day.replace(day=start_day)
    previous = day.replace(day=1) - timedelta(days=1)
    return previous.replace(day=start_day)


class TraceBudget:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        monthly_units: int,
        sample_rate: float,
        period_start_day: int = 1,
        *,
        draw: Draw = SYSTEM_RANDOM.random,
        today: Today = utc_today,
    ) -> None:
        self.sessions = sessions
        self.monthly_units = monthly_units
        self.sample_rate = sample_rate
        self.period_start_day = period_start_day
        self.draw = draw
        self.today = today
        self.warned_for: date | None = None

    def sampled(self) -> bool:
        return self.sample_rate > 0 and self.draw() < self.sample_rate

    async def reserve(self, units: int) -> bool:
        period = period_start(self.today(), self.period_start_day)
        reserved = units <= self.monthly_units and await self.add_units(period, units)
        if not reserved and self.warned_for != period:
            self.warned_for = period
            logger.warning(
                "Langfuse cap of %s units reached for the period from %s: answers go on, without traces.",
                f"{self.monthly_units:,}",
                period.strftime("%d %B %Y"),
            )
        return reserved

    async def add_units(self, period: date, units: int) -> bool:
        statement = (
            insert(LangfuseUsage)
            .values(month=period, units=units)
            .on_conflict_do_update(
                index_elements=[LangfuseUsage.month],
                set_={"units": LangfuseUsage.units + units},
                where=LangfuseUsage.units + units <= self.monthly_units,
            )
            .returning(LangfuseUsage.units)
        )
        async with self.sessions.begin() as session:
            result = await session.execute(statement)
            return result.scalar_one_or_none() is not None

    async def allow(self, units: int = UNITS_PER_TRACE) -> bool:
        return self.sampled() and await self.reserve(units)
