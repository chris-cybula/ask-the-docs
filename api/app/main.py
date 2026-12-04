# API entry point
# FastAPI app with health checks for the API and the database (Postgres with pgvector); GET /search, which returns the chunks
# that best match a question as JSON, by hybrid (default), vector or keyword search, so the three can be compared on the same
# question, or by the full pipeline (rerank: hybrid top 20 reranked by Voyage, best 5 above the score threshold); and
# POST /ask, which runs the full pipeline and has Claude answer from those chunks with numbered citations, returning the
# answer, the sources, the model, the prompt version and the cost; POST /ask/stream does the same as Server-Sent Events
# (sources, then the answer text as Claude writes it, then done with the checked answer). POST /ask/agent answers in agent
# mode for hard questions: Claude runs up to 4 searches of its own before answering (app/answer/agent.py), same response
# shape as /ask. Questions are trimmed and must be
# 1 to 1,000 characters. Requests from other websites or other host names are
# refused before they reach an endpoint. In vector mode a missing Voyage key, a reached token budget, Voyage being down or
# chunks embedded with another model give a clear 503 with what to do; hybrid mode falls back to keyword results with a
# note instead, and keyword mode never needs Voyage. /ask gives a clear 503 when the Anthropic key is missing, the monthly
# Claude budget is reached or Claude doesn't answer; /ask/stream gives the same 503 for a missing key before streaming, and
# an error event for the rest, since the stream has already started.
# Search requests share one pacer so they stay under Voyage's rate limits, and retry Voyage only twice so an outage answers
# within seconds; Claude calls share one client with a 30-second timeout and one retry.
# POST /answers/{id}/feedback saves a thumbs up or down (and an optional comment) on a saved answer, 404 for an unknown
# one; GET /docs/info gives the docs name, pinned commit and how many pages and chunks are searchable, for the chat screen.
# The answer endpoints are traced in Langfuse when its keys are set, within the monthly unit cap and sample rate; each
# trace carries the prompt version, the answer and embedding models and the docs commit. Only the app's own spans are
# sent: the Anthropic SDK's automatic spans would duplicate the answer step and cost extra units.

import logging
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Annotated

import anthropic
import httpx
from anthropic import AsyncAnthropic
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langfuse import Langfuse, is_langfuse_span
from pydantic import BaseModel, StringConstraints
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.middleware.base import RequestResponseEndpoint

from app.answer.agent import answer_with_agent
from app.answer.answer import Answer, answer_question, error_detail
from app.answer.prompt import ANSWER_MODEL, PROMPT_VERSION
from app.answer.store import SavedFeedback, Vote, save_feedback
from app.answer.stream import stream_answer
from app.claude import ClaudeClient, ClaudeError
from app.config import Settings, get_settings
from app.db import get_session, get_sessionmaker
from app.request_guard import refusal_reason
from app.search.hybrid import (
    SearchHit,
    SearchMode,
    SearchResult,
    hybrid_search,
    keyword_only,
    vector_only,
)
from app.search.rerank import RERANK_KEEP
from app.search.rerank import search as full_search
from app.search.vector import DEFAULT_LIMIT, MAX_LIMIT, SearchModelError
from app.tables import StoredChunk
from app.tracing.budget import TraceBudget
from app.tracing.tracer import NO_TRACER, Tracer, mask_keys
from app.voyage import EMBEDDING_MODEL, Pacer, VoyageBudgetError, VoyageClient, VoyageError
from ingest.source import UMBRACO_CMS_17

SEARCH_RETRIES = 2

SEARCH_TIMEOUT = httpx.Timeout(15.0, connect=5.0)

MAX_QUESTION_CHARS = 1000

CLAUDE_RETRIES = 1

CLAUDE_TIMEOUT = anthropic.Timeout(30.0, connect=5.0)


def show_app_logs() -> None:
    app_logger = logging.getLogger("app")
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)-9s %(message)s"))
        app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)


show_app_logs()

app = FastAPI(title="Ask the Docs API")

logger = logging.getLogger(__name__)


@app.middleware("http")
async def refuse_other_websites(request: Request, call_next: RequestResponseEndpoint) -> Response:
    reason = refusal_reason(request.headers, get_settings().api_allowed_hosts)
    if reason is not None:
        logger.warning("Refused %s %s: %s", request.method, request.url.path, reason)
        return JSONResponse(status_code=403, content={"detail": reason})
    return await call_next(request)


@app.exception_handler(ConnectionRefusedError)
@app.exception_handler(OperationalError)
async def database_unreachable(_request: Request, _error: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "The database isn't reachable. Is Postgres running? Try: docker compose up -d --wait db"
        },
    )


class HealthResponse(BaseModel):
    status: str


class DatabaseHealth(BaseModel):
    status: str

    pgvector: str


@app.get("/health")
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/health/database")
async def database_health(
    session: Annotated[AsyncSession, Depends(get_session)],
) -> DatabaseHealth:
    version = await session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    if version is None:
        raise HTTPException(
            status_code=503,
            detail="pgvector isn't enabled. Create the tables: alembic upgrade head",
        )
    return DatabaseHealth(status="ok", pgvector=version)


class SearchResponse(BaseModel):
    question: str

    mode: SearchMode

    model: str

    fallback: str | None

    results: list[SearchHit]


NO_KEY_DETAIL = (
    "Search needs Voyage AI, but VOYAGE_API_KEY isn't set. Add it to api/.env (see .env.example)."
)


@lru_cache
def get_search_pacer(requests_per_minute: int, tokens_per_minute: int) -> Pacer:
    return Pacer(requests_per_minute, tokens_per_minute)


async def get_voyage(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[VoyageClient | None]:
    if settings.voyage_api_key is None or not settings.voyage_api_key.get_secret_value():
        yield None
        return
    pacer = get_search_pacer(settings.voyage_requests_per_minute, settings.voyage_tokens_per_minute)
    async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT) as http:
        yield VoyageClient(
            http,
            settings.voyage_api_key.get_secret_value(),
            get_sessionmaker(settings.database_url),
            settings.voyage_token_budget,
            pacer=pacer,
            max_retries=SEARCH_RETRIES,
        )


@app.get("/search")
async def search(
    session: Annotated[AsyncSession, Depends(get_session)],
    voyage: Annotated[VoyageClient | None, Depends(get_voyage)],
    q: Annotated[str, Query(min_length=1, max_length=MAX_QUESTION_CHARS)],
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    mode: SearchMode = "hybrid",
) -> SearchResponse:
    question = q.strip()
    if not question:
        raise HTTPException(status_code=422, detail="The question is empty.")
    try:
        result: SearchResult
        if mode == "keyword":
            result = await keyword_only(session, question, limit)
        elif mode == "vector":
            if voyage is None:
                raise HTTPException(status_code=503, detail=NO_KEY_DETAIL)
            result = await vector_only(session, voyage, question, limit)
        elif mode == "rerank":
            result = await full_search(session, voyage, question, min(limit, RERANK_KEEP))
        else:
            result = await hybrid_search(session, voyage, question, limit)
    except VoyageBudgetError as error:
        logger.warning("Search refused: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except VoyageError as error:
        logger.warning("Search failed at Voyage AI: %s", error)
        raise HTTPException(
            status_code=503,
            detail=f"Search is unavailable because Voyage AI didn't answer. Try again soon. ({error})",
        ) from error
    except SearchModelError as error:
        logger.warning("Search refused: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    return SearchResponse(
        question=question,
        mode=mode,
        model=EMBEDDING_MODEL,
        fallback=result.fallback,
        results=result.hits,
    )


NO_CLAUDE_KEY_DETAIL = (
    "Answers need Claude, but ANTHROPIC_API_KEY isn't set. Add it to api/.env (see .env.example)."
)


@lru_cache
def get_anthropic(api_key: str) -> AsyncAnthropic:
    return AsyncAnthropic(api_key=api_key, timeout=CLAUDE_TIMEOUT, max_retries=CLAUDE_RETRIES)


async def get_claude(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ClaudeClient | None:
    if settings.anthropic_api_key is None or not settings.anthropic_api_key.get_secret_value():
        return None
    return ClaudeClient(
        get_anthropic(settings.anthropic_api_key.get_secret_value()),
        get_sessionmaker(settings.database_url),
        settings.claude_monthly_budget_usd,
    )


async def require_claude(
    claude: Annotated[ClaudeClient | None, Depends(get_claude)],
) -> ClaudeClient:
    if claude is None:
        raise HTTPException(status_code=503, detail=NO_CLAUDE_KEY_DETAIL)
    return claude


Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]


TRACE_METADATA = {
    "prompt_version": PROMPT_VERSION,
    "answer_model": ANSWER_MODEL,
    "embedding_model": EMBEDDING_MODEL,
    "docs": "Umbraco CMS 17",
    "docs_commit": UMBRACO_CMS_17.commit,
}


@lru_cache
def get_langfuse(public_key: str, secret_key: str, base_url: str) -> Langfuse:
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        mask=mask_keys,
        should_export_span=is_langfuse_span,
    )


@lru_cache
def get_trace_budget(
    database_url: str, monthly_units: int, sample_rate: float, period_start_day: int
) -> TraceBudget:
    return TraceBudget(get_sessionmaker(database_url), monthly_units, sample_rate, period_start_day)


async def get_tracer(settings: Annotated[Settings, Depends(get_settings)]) -> Tracer:
    secret = settings.langfuse_secret_key
    if not settings.langfuse_public_key or secret is None or not secret.get_secret_value():
        return NO_TRACER
    return Tracer(
        get_langfuse(
            settings.langfuse_public_key, secret.get_secret_value(), settings.langfuse_base_url
        ),
        get_trace_budget(
            settings.database_url,
            settings.langfuse_monthly_units,
            settings.langfuse_sample_rate,
            settings.langfuse_period_start_day,
        ),
        TRACE_METADATA,
    )


class AskRequest(BaseModel):
    question: Question


class AskResponse(Answer):
    question: str


@app.post("/ask")
async def ask(
    request: AskRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    voyage: Annotated[VoyageClient | None, Depends(get_voyage)],
    claude: Annotated[ClaudeClient, Depends(require_claude)],
    tracer: Annotated[Tracer, Depends(get_tracer)],
) -> AskResponse:
    try:
        answer = await answer_question(session, voyage, claude, request.question, tracer)
    except ClaudeError as error:
        logger.warning("Answer failed: %s", error)
        raise HTTPException(status_code=503, detail=error_detail(error)) from error
    return AskResponse(question=request.question, **answer.model_dump())


@app.post("/ask/agent")
async def ask_agent(
    request: AskRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    voyage: Annotated[VoyageClient | None, Depends(get_voyage)],
    claude: Annotated[ClaudeClient, Depends(require_claude)],
    tracer: Annotated[Tracer, Depends(get_tracer)],
) -> AskResponse:
    try:
        answer = await answer_with_agent(session, voyage, claude, request.question, tracer)
    except ClaudeError as error:
        logger.warning("Agent answer failed: %s", error)
        raise HTTPException(status_code=503, detail=error_detail(error)) from error
    return AskResponse(question=request.question, **answer.model_dump())


@app.post("/ask/stream", response_class=EventSourceResponse)
async def ask_stream(
    request: AskRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    voyage: Annotated[VoyageClient | None, Depends(get_voyage)],
    claude: Annotated[ClaudeClient, Depends(require_claude)],
    tracer: Annotated[Tracer, Depends(get_tracer)],
) -> AsyncIterator[ServerSentEvent]:
    async for event in stream_answer(session, voyage, claude, request.question, tracer):
        yield event


class FeedbackRequest(BaseModel):
    vote: Vote

    comment: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)] | None = None


@app.post("/answers/{answer_id}/feedback")
async def answer_feedback(
    answer_id: int,
    request: FeedbackRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> SavedFeedback:
    saved = await save_feedback(session, answer_id, request.vote, request.comment or None)
    if saved is None:
        raise HTTPException(status_code=404, detail="There's no answer with that id.")
    return saved


class DocsInfo(BaseModel):
    name: str

    commit: str

    pages: int

    chunks: int


@app.get("/docs/info")
async def docs_info(session: Annotated[AsyncSession, Depends(get_session)]) -> DocsInfo:
    row = (
        await session.execute(
            select(
                func.count(StoredChunk.id),
                func.count(func.distinct(func.split_part(StoredChunk.url, "#", 1))),
            )
        )
    ).one()
    return DocsInfo(
        name="Umbraco CMS 17", commit=UMBRACO_CMS_17.commit, chunks=row[0], pages=row[1]
    )
