# Claude client with a monthly budget
# The only way the app calls Claude. Each call first reserves its worst-case cost in claude_calls under a database lock: every
# prompt character counted as one token at the cache-write price, plus max_tokens at the output price. The call is refused,
# with nothing sent, when this calendar month's (UTC) total plus that worst case would pass the monthly budget in US dollars.
# After Claude answers, the row is charged the real cost from the token counts Claude reports (input, cache writes, cache
# reads, output), and keeps the model, prompt version and stop reason, so evals can compare models and prompt versions.
# An error answer from Claude costs nothing and is logged as failed; a timeout or a dropped connection may have reached
# Claude, so the reservation stays. stream() does the same while yielding the answer text piece by piece and the full reply
# last; an error after text has started keeps the reservation, and a stream stopped early (the reader left) is logged as
# cancelled with its reservation kept, since Claude billed whatever it wrote before the connection closed. create() can ask
# for structured output (a JSON schema the reply must follow), which the eval judge uses, or offer tools (agent mode):
# the tool definitions count toward the worst case, and the reply carries Claude's tool calls and its content blocks, thinking
# blocks included and unchanged, so the caller can send them back with the tool results.
# Prices are per million tokens: Claude Haiku 5.5 for answers (with its higher rates for prompts over 100K tokens) and
# Claude Sonnet 5.5 for the eval judge, at its standard rates since judge prompts stay small.

import json
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

import anthropic
import anyio
from anthropic import AsyncAnthropic
from anthropic.types import (
    JSONOutputFormatParam,
    Message,
    MessageParam,
    OutputConfigParam,
    TextBlockParam,
    ToolChoiceParam,
    ToolParam,
)
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.tables import ClaudeCall

BUDGET_LOCK_ID = 4_204_013

MILLION = Decimal(1_000_000)

LONG_PROMPT_TOKENS = 100_000

Effort = Literal["low", "medium", "high", "xhigh", "max"]


@dataclass(frozen=True)
class Rates:
    input: Decimal

    output: Decimal

    cache_write: Decimal

    cache_read: Decimal


@dataclass(frozen=True)
class ModelPrice:
    short: Rates

    long: Rates

    def rates(self, prompt_tokens: int) -> Rates:
        return self.long if prompt_tokens > LONG_PROMPT_TOKENS else self.short


SONNET_5_5 = Rates(
    input=Decimal("2.00"),
    output=Decimal("10.00"),
    cache_write=Decimal("2.50"),
    cache_read=Decimal("0.10"),
)

PRICES: dict[str, ModelPrice] = {
    "claude-sonnet-5-5": ModelPrice(short=SONNET_5_5, long=SONNET_5_5),
    "claude-haiku-5-5": ModelPrice(
        short=Rates(
            input=Decimal("0.10"),
            output=Decimal("0.50"),
            cache_write=Decimal("0.125"),
            cache_read=Decimal("0.01"),
        ),
        long=Rates(
            input=Decimal("0.50"),
            output=Decimal("2.50"),
            cache_write=Decimal("0.625"),
            cache_read=Decimal("0.05"),
        ),
    ),
}


class ClaudeError(Exception):
    def __init__(self, message: str, maybe_billed: bool = False) -> None:
        super().__init__(message)
        self.maybe_billed = maybe_billed


class ClaudeBudgetError(ClaudeError):
    def __init__(self, spent: Decimal, needed: Decimal, budget: Decimal) -> None:
        super().__init__(
            f"Claude monthly budget reached: ${spent:.4f} spent this month plus ${needed:.4f} worst case for this call "
            f"would pass the ${budget:.2f} budget. Nothing was sent."
        )
        self.spent = spent
        self.needed = needed
        self.budget = budget


class ClaudeReply(BaseModel):
    text: str

    model: str

    prompt_version: str

    stop_reason: str | None

    input_tokens: int

    output_tokens: int

    cache_write_tokens: int

    cache_read_tokens: int

    cost_usd: Decimal

    call_id: int

    tool_calls: list["ToolCall"] = []

    content: list[dict[str, Any]] = []


class ToolCall(BaseModel):
    id: str

    name: str

    input: dict[str, Any]


def utc_now() -> datetime:
    return datetime.now(UTC)


def month_start(now: datetime) -> datetime:
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def price_of(model: str) -> ModelPrice:
    try:
        return PRICES[model]
    except KeyError as error:
        raise ClaudeError(f"No price is set for {model}, so its cost can't be guarded.") from error


def prompt_chars(system: list[TextBlockParam], messages: list[MessageParam]) -> int:
    chars = sum(len(block["text"]) for block in system)
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            chars += len(content)
        else:
            chars += sum(len(str(block)) for block in content)
    return chars


def worst_case_cost(model: str, prompt_tokens: int, max_tokens: int) -> Decimal:
    rates = price_of(model).rates(prompt_tokens)
    return (prompt_tokens * rates.cache_write + max_tokens * rates.output) / MILLION


def real_cost(model: str, message: Message) -> Decimal:
    usage = message.usage
    cache_write = usage.cache_creation_input_tokens or 0
    cache_read = usage.cache_read_input_tokens or 0
    rates = price_of(model).rates(usage.input_tokens + cache_write + cache_read)
    return (
        usage.input_tokens * rates.input
        + cache_write * rates.cache_write
        + cache_read * rates.cache_read
        + usage.output_tokens * rates.output
    ) / MILLION


def tool_calls(message: Message) -> list[ToolCall]:
    return [
        ToolCall(id=block.id, name=block.name, input=dict(block.input))
        for block in message.content
        if block.type == "tool_use"
    ]


def reply_content(message: Message) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for block in message.content:
        if block.type == "thinking":
            content.append(
                {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
            )
        elif block.type == "redacted_thinking":
            content.append({"type": "redacted_thinking", "data": block.data})
        elif block.type == "text":
            content.append({"type": "text", "text": block.text})
        elif block.type == "tool_use":
            content.append(
                {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
            )
    return content


def answer_text(message: Message) -> str:
    return "".join(block.text for block in message.content if block.type == "text").strip()


async def spent_this_month(session: AsyncSession, now: datetime) -> Decimal:
    total = await session.scalar(
        select(func.coalesce(func.sum(ClaudeCall.cost_usd), 0)).where(
            ClaudeCall.created_at >= month_start(now)
        )
    )
    return Decimal(total or 0)


logger = logging.getLogger(__name__)


class ClaudeClient:
    def __init__(
        self,
        client: AsyncAnthropic,
        sessions: async_sessionmaker[AsyncSession],
        monthly_budget: Decimal,
    ) -> None:
        self.client = client
        self.sessions = sessions
        self.monthly_budget = monthly_budget

    async def reserve(
        self, purpose: str, model: str, prompt_version: str, worst_case: Decimal
    ) -> int:
        async with self.sessions.begin() as session:
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": BUDGET_LOCK_ID}
            )
            spent = await spent_this_month(session, utc_now())
            if spent + worst_case > self.monthly_budget:
                raise ClaudeBudgetError(spent=spent, needed=worst_case, budget=self.monthly_budget)
            call = ClaudeCall(
                purpose=purpose,
                model=model,
                prompt_version=prompt_version,
                status="reserved",
                reserved_usd=worst_case,
                cost_usd=worst_case,
                input_tokens=0,
                output_tokens=0,
                cache_write_tokens=0,
                cache_read_tokens=0,
            )
            session.add(call)
            await session.flush()
            return call.id

    async def close(self, call_id: int, status: str, keep_reservation: bool, error: str) -> None:
        async with self.sessions.begin() as session:
            call = await session.get_one(ClaudeCall, call_id)
            call.status = status
            if not keep_reservation:
                call.cost_usd = Decimal(0)
            call.error = error
            call.finished_at = utc_now()

    async def failure(
        self, call_id: int, error: anthropic.APIError, output_started: bool = False
    ) -> ClaudeError:
        if isinstance(error, anthropic.APIConnectionError) or output_started:
            reason = f"Claude didn't answer ({error.__class__.__name__}: {error})."
            await self.close(call_id, "unknown", keep_reservation=True, error=reason)
            return ClaudeError(reason, maybe_billed=True)
        if isinstance(error, anthropic.RateLimitError):
            await self.close(call_id, "failed", keep_reservation=False, error=str(error))
            return ClaudeError(
                "Claude is getting too many requests right now. Try again in a minute."
            )
        status = error.status_code if isinstance(error, anthropic.APIStatusError) else "error"
        reason = f"Claude answered {status}: {error.message}"
        await self.close(call_id, "failed", keep_reservation=False, error=reason)
        return ClaudeError(reason)

    async def charge(self, call_id: int, message: Message, cost: Decimal) -> None:
        usage = message.usage
        async with self.sessions.begin() as session:
            call = await session.get_one(ClaudeCall, call_id)
            call.status = "answered"
            call.cost_usd = cost
            call.input_tokens = usage.input_tokens
            call.output_tokens = usage.output_tokens
            call.cache_write_tokens = usage.cache_creation_input_tokens or 0
            call.cache_read_tokens = usage.cache_read_input_tokens or 0
            call.stop_reason = message.stop_reason
            call.finished_at = utc_now()

    async def finish(
        self, call_id: int, purpose: str, model: str, prompt_version: str, message: Message
    ) -> ClaudeReply:
        cost = real_cost(model, message)
        await self.charge(call_id, message, cost)
        usage = message.usage
        logger.info(
            "Claude %s (%s, %s): %d in, %d cache write, %d cache read, %d out, $%.6f, stop %s",
            purpose,
            model,
            prompt_version,
            usage.input_tokens,
            usage.cache_creation_input_tokens or 0,
            usage.cache_read_input_tokens or 0,
            usage.output_tokens,
            cost,
            message.stop_reason,
        )
        return ClaudeReply(
            text=answer_text(message),
            model=model,
            prompt_version=prompt_version,
            stop_reason=message.stop_reason,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cost_usd=cost,
            call_id=call_id,
            tool_calls=tool_calls(message),
            content=reply_content(message),
        )

    async def create(
        self,
        *,
        purpose: str,
        model: str,
        prompt_version: str,
        system: list[TextBlockParam],
        messages: list[MessageParam],
        max_tokens: int,
        effort: Effort = "low",
        output_format: JSONOutputFormatParam | None = None,
        tools: list[ToolParam] | None = None,
        tool_choice: ToolChoiceParam | None = None,
    ) -> ClaudeReply:
        tool_chars = len(json.dumps(tools)) if tools else 0
        worst_case = worst_case_cost(model, prompt_chars(system, messages) + tool_chars, max_tokens)
        call_id = await self.reserve(purpose, model, prompt_version, worst_case)
        output_config: OutputConfigParam = {"effort": effort}
        if output_format is not None:
            output_config["format"] = output_format
        extra: dict[str, Any] = {}
        if tools:
            extra["tools"] = tools
        if tool_choice is not None:
            extra["tool_choice"] = tool_choice
        try:
            message = await self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                output_config=output_config,
                **extra,
            )
        except anthropic.APIError as error:
            raise await self.failure(call_id, error) from error
        return await self.finish(call_id, purpose, model, prompt_version, message)

    async def stream(
        self,
        *,
        purpose: str,
        model: str,
        prompt_version: str,
        system: list[TextBlockParam],
        messages: list[MessageParam],
        max_tokens: int,
        effort: Effort = "low",
    ) -> AsyncGenerator[str | ClaudeReply]:
        worst_case = worst_case_cost(model, prompt_chars(system, messages), max_tokens)
        call_id = await self.reserve(purpose, model, prompt_version, worst_case)
        closed = False
        output_started = False
        try:
            try:
                async with self.client.messages.stream(
                    model=model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=messages,
                    output_config={"effort": effort},
                ) as stream:
                    async for delta in stream.text_stream:
                        output_started = True
                        yield delta
                    message = await stream.get_final_message()
            except anthropic.APIError as error:
                closed = True
                raise await self.failure(call_id, error, output_started) from error
            reply = await self.finish(call_id, purpose, model, prompt_version, message)
            closed = True
            yield reply
        finally:
            if not closed:
                with anyio.CancelScope(shield=True):
                    await self.close(
                        call_id,
                        "cancelled",
                        keep_reservation=True,
                        error="Stopped before the end: the reader left.",
                    )
                logger.info("Claude %s stream stopped early (call %d)", purpose, call_id)
