# Voyage AI client with a token budget
# The only way the app calls Voyage AI. Each call reserves its worst case (one token per character) in voyage_calls under a database
# lock, is refused when the all-time total would pass the budget (default: the 200M free tokens), and is then charged the tokens
# Voyage reports. Failed calls count 0; calls that may have reached Voyage without an answer keep their reservation.
# Paces every request to the account's rate limits (default: the free tier's 3 requests and 10K tokens a minute), retries 429, 5xx
# and network errors with exponential backoff, and stops on any other error with Voyage's message. Ingest keeps the default
# 8 retries; a web request passes fewer so a Voyage outage turns into a quick error instead of minutes of waiting.
# Two endpoints: embeddings (voyage-4) and rerank (rerank-3), which scores how well each document answers a query. A rerank
# call's worst case counts the query once per document plus every document, the way Voyage bills it.

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.tables import EMBEDDING_DIMENSIONS, VoyageCall

VOYAGE_EMBEDDINGS_URL = "https://api.voyageai.com/v1/embeddings"

VOYAGE_RERANK_URL = "https://api.voyageai.com/v1/rerank"

EMBEDDING_MODEL = "voyage-4"

EMBEDDING_MODELS = ("voyage-4", "voyage-4-lite")

RERANK_MODEL = "rerank-3"


VOYAGE_FREE_TOKENS = 200_000_000

FREE_TIER_REQUESTS_PER_MINUTE = 3

FREE_TIER_TOKENS_PER_MINUTE = 10_000

CHARS_PER_TOKEN_GUESS = 3

WINDOW_SECONDS = 60.0

MAX_RETRIES = 8

MAX_WAIT_SECONDS = 60.0

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

BUDGET_LOCK_ID = 4_204_012

InputType = Literal["document", "query"]

Sleep = Callable[[float], Awaitable[None]]

Clock = Callable[[], float]

BeforeSend = Callable[[], Awaitable[None]]

Parsed = TypeVar("Parsed")


class VoyageError(Exception):
    def __init__(self, message: str, maybe_billed: bool = False) -> None:
        super().__init__(message)
        self.maybe_billed = maybe_billed


class VoyageBudgetError(VoyageError):
    def __init__(self, used: int, needed: int, budget: int) -> None:
        super().__init__(
            f"Voyage token budget reached: {used:,} tokens counted so far plus {needed:,} worst case for this call "
            f"would pass the {budget:,} token budget. Nothing was sent."
        )
        self.used = used
        self.needed = needed
        self.budget = budget


class EmbeddingItem(BaseModel):
    index: int

    embedding: list[float]


class EmbeddingUsage(BaseModel):
    total_tokens: int


class EmbeddingResponse(BaseModel):
    data: list[EmbeddingItem]

    model: str

    usage: EmbeddingUsage


class Embeddings(BaseModel):
    vectors: list[list[float]]

    tokens: int


class RerankItem(BaseModel):
    index: int

    relevance_score: float


class RerankResponse(BaseModel):
    data: list[RerankItem]

    usage: EmbeddingUsage


class Reranked(BaseModel):
    scores: list[tuple[int, float]]

    tokens: int


@dataclass
class Answer:
    response: httpx.Response

    maybe_sent_before: int


def utc_now() -> datetime:
    return datetime.now(UTC)


def worst_case_tokens(texts: list[str]) -> int:
    return sum(max(len(item), 1) for item in texts)


def rerank_worst_case(query: str, documents: list[str]) -> int:
    return max(len(query), 1) * len(documents) + worst_case_tokens(documents)


def error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])
    return response.text[:200]


def token_guess(texts: list[str]) -> int:
    return sum(len(item) for item in texts) // CHARS_PER_TOKEN_GUESS + len(texts)


class Pacer:
    def __init__(
        self,
        requests_per_minute: int,
        tokens_per_minute: int,
        *,
        clock: Clock = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.clock = clock
        self.sleep = sleep
        self.sent: deque[tuple[float, int]] = deque()

    def forget_old(self, now: float) -> None:
        while self.sent and now - self.sent[0][0] >= WINDOW_SECONDS:
            self.sent.popleft()

    def fits(self, tokens: int) -> bool:
        if not self.sent:
            return True
        used = sum(count for _, count in self.sent)
        return len(self.sent) < self.requests_per_minute and used + tokens <= self.tokens_per_minute

    async def wait(self, tokens: int) -> None:
        while True:
            now = self.clock()
            self.forget_old(now)
            if self.fits(tokens):
                self.sent.append((now, tokens))
                return
            await self.sleep(self.sent[0][0] + WINDOW_SECONDS - now + 0.5)

    def correct_last(self, tokens: int) -> None:
        if self.sent:
            self.sent[-1] = (self.sent[-1][0], tokens)


def wait_seconds(attempt: int, retry_delay: float) -> float:
    return float(min(retry_delay * 2**attempt, MAX_WAIT_SECONDS))


async def post_with_retries(
    client: httpx.AsyncClient,
    api_key: str,
    payload: dict[str, object],
    retry_delay: float,
    sleep: Sleep,
    before_send: BeforeSend | None = None,
    max_retries: int = MAX_RETRIES,
    url: str = VOYAGE_EMBEDDINGS_URL,
) -> Answer:
    headers = {"Authorization": f"Bearer {api_key}"}
    maybe_sent = 0
    for attempt in range(max_retries + 1):
        if before_send:
            await before_send()
        try:
            response = await client.post(url, json=payload, headers=headers)
        except httpx.TransportError as error:
            if not isinstance(error, NOT_SENT_ERRORS):
                maybe_sent += 1
            if attempt == max_retries:
                raise VoyageError(
                    f"Voyage AI couldn't be reached ({error}).", maybe_billed=maybe_sent > 0
                ) from error
        else:
            if response.status_code == httpx.codes.OK:
                return Answer(response=response, maybe_sent_before=maybe_sent)
            if response.status_code not in RETRY_STATUSES or attempt == max_retries:
                raise VoyageError(
                    f"Voyage AI answered {response.status_code}: {error_detail(response)}",
                    maybe_billed=maybe_sent > 0,
                )
        await sleep(wait_seconds(attempt, retry_delay))
    raise VoyageError("Voyage AI didn't answer.", maybe_billed=maybe_sent > 0)


def read_embeddings(response: httpx.Response, count: int) -> Embeddings:
    try:
        parsed = EmbeddingResponse.model_validate(response.json())
    except (ValueError, ValidationError) as error:
        raise VoyageError(
            f"Voyage AI sent an answer that isn't embeddings ({error}).", maybe_billed=True
        ) from error
    items = sorted(parsed.data, key=lambda item: item.index)
    if len(items) != count:
        raise VoyageError(
            f"Voyage AI returned {len(items)} vectors for {count} texts.", maybe_billed=True
        )
    wrong = [item.index for item in items if len(item.embedding) != EMBEDDING_DIMENSIONS]
    if wrong:
        raise VoyageError(
            f"Voyage AI returned vectors that don't have {EMBEDDING_DIMENSIONS} numbers (inputs {wrong[:5]}).",
            maybe_billed=True,
        )
    return Embeddings(vectors=[item.embedding for item in items], tokens=parsed.usage.total_tokens)


def read_rerank(response: httpx.Response, count: int) -> Reranked:
    try:
        parsed = RerankResponse.model_validate(response.json())
    except (ValueError, ValidationError) as error:
        raise VoyageError(
            f"Voyage AI sent an answer that isn't rerank scores ({error}).", maybe_billed=True
        ) from error
    indexes = [item.index for item in parsed.data]
    if len(set(indexes)) != len(indexes) or any(not 0 <= index < count for index in indexes):
        raise VoyageError(
            f"Voyage AI returned rerank indexes {indexes[:10]} for {count} documents.",
            maybe_billed=True,
        )
    items = sorted(parsed.data, key=lambda item: item.relevance_score, reverse=True)
    return Reranked(
        scores=[(item.index, item.relevance_score) for item in items],
        tokens=parsed.usage.total_tokens,
    )


async def tokens_used(session: AsyncSession) -> int:
    total = await session.scalar(select(func.coalesce(func.sum(VoyageCall.tokens), 0)))
    return int(total or 0)


class VoyageClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        api_key: str,
        sessions: async_sessionmaker[AsyncSession],
        token_budget: int,
        *,
        pacer: Pacer | None = None,
        retry_delay: float = 1.0,
        sleep: Sleep = asyncio.sleep,
        max_retries: int = MAX_RETRIES,
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        self.http = http
        self.embedding_model = embedding_model
        self.api_key = api_key
        self.sessions = sessions
        self.token_budget = token_budget
        self.pacer = pacer
        self.retry_delay = retry_delay
        self.sleep = sleep
        self.max_retries = max_retries

    def paced(self, tokens: int) -> BeforeSend | None:
        pacer = self.pacer
        if pacer is None:
            return None

        async def wait() -> None:
            await pacer.wait(tokens)

        return wait

    async def check_budget(self, needed: int) -> int:
        async with self.sessions() as session:
            used = await tokens_used(session)
        if used + needed > self.token_budget:
            raise VoyageBudgetError(used=used, needed=needed, budget=self.token_budget)
        return used

    async def reserve(
        self, purpose: str, texts: int, worst_case: int, model: str = EMBEDDING_MODEL
    ) -> int:
        async with self.sessions.begin() as session:
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": BUDGET_LOCK_ID}
            )
            used = await tokens_used(session)
            if used + worst_case > self.token_budget:
                raise VoyageBudgetError(used=used, needed=worst_case, budget=self.token_budget)
            call = VoyageCall(
                purpose=purpose,
                model=model,
                status="reserved",
                texts=texts,
                reserved_tokens=worst_case,
                tokens=worst_case,
            )
            session.add(call)
            await session.flush()
            return call.id

    async def finish(
        self, call_id: int, status: str, tokens: int, error: str | None = None
    ) -> None:
        async with self.sessions.begin() as session:
            call = await session.get_one(VoyageCall, call_id)
            call.status = status
            call.tokens = tokens
            call.error = error
            call.finished_at = utc_now()

    async def send(
        self,
        url: str,
        payload: dict[str, object],
        call_id: int,
        worst_case: int,
        guess: int,
        read: Callable[[httpx.Response], Parsed],
        tokens_of: Callable[[Parsed], int],
    ) -> Parsed:
        try:
            answer = await post_with_retries(
                self.http,
                self.api_key,
                payload,
                self.retry_delay,
                self.sleep,
                self.paced(guess),
                self.max_retries,
                url,
            )
            result = read(answer.response)
        except VoyageError as error:
            if error.maybe_billed:
                await self.finish(call_id, "unknown", worst_case, str(error))
            else:
                await self.finish(call_id, "failed", 0, str(error))
            raise
        tokens = tokens_of(result)
        if self.pacer:
            self.pacer.correct_last(tokens)
        counted = tokens + answer.maybe_sent_before * worst_case
        await self.finish(call_id, "answered", counted)
        return result

    async def embed(self, texts: list[str], input_type: InputType, purpose: str) -> Embeddings:
        worst_case = worst_case_tokens(texts)
        call_id = await self.reserve(purpose, len(texts), worst_case, self.embedding_model)
        payload: dict[str, object] = {
            "input": texts,
            "model": self.embedding_model,
            "input_type": input_type,
            "output_dimension": EMBEDDING_DIMENSIONS,
        }
        return await self.send(
            VOYAGE_EMBEDDINGS_URL,
            payload,
            call_id,
            worst_case,
            token_guess(texts),
            lambda response: read_embeddings(response, len(texts)),
            lambda result: result.tokens,
        )

    async def rerank(self, query: str, documents: list[str], purpose: str) -> Reranked:
        worst_case = rerank_worst_case(query, documents)
        call_id = await self.reserve(purpose, len(documents), worst_case, RERANK_MODEL)
        payload: dict[str, object] = {
            "query": query,
            "documents": documents,
            "model": RERANK_MODEL,
        }
        return await self.send(
            VOYAGE_RERANK_URL,
            payload,
            call_id,
            worst_case,
            token_guess([query] * len(documents) + documents),
            lambda response: read_rerank(response, len(documents)),
            lambda result: result.tokens,
        )
