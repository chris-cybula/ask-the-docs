# Shared test fixtures
# Postgres test database (ask_the_docs_test, or TEST_DATABASE_URL) with pgvector, the database marker,
# a block on the app's own database, a block on every real AI provider or Langfuse request (httpx, httpx2 and requests), tracing off by default; for the answer tests, a few docs chunks
# (chunks), a fake Claude with no Voyage (use_claude), and clean dependency overrides after every test.

import importlib
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import suppress
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
import requests.adapters
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.db import get_session
from app.main import app, get_claude, get_tracer, get_voyage
from app.tables import Base, StoredChunk
from app.tracing.tracer import NO_TRACER, Tracer
from tests.fake_claude import FakeClaude, swap_claude
from tests.fake_voyage import direction
from tests.safety import DatabaseNotRequestedError, RealAiCallBlockedError

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://docs:docs@127.0.0.1:5433/ask_the_docs_test"
)

AI_API_DOMAINS = ("anthropic.com", "claude.com", "voyageai.com", "openai.com", "langfuse.com")

AI_KEY_PREFIXES = ("ANTHROPIC_", "VOYAGE_", "OPENAI_", "LANGFUSE_")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if "database" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.database)


def is_ai_api(host: str) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in AI_API_DOMAINS)


def refuse_ai_api(send: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:

    def guarded_send(transport: Any, request: Any) -> Any:
        if is_ai_api(request.url.host):
            raise RealAiCallBlockedError(f"A test tried to call a real AI API: {request.url}")
        return send(transport, request)

    return guarded_send


def refuse_ai_api_async(
    send: Callable[[Any, Any], Awaitable[Any]],
) -> Callable[[Any, Any], Awaitable[Any]]:

    async def guarded_send(transport: Any, request: Any) -> Any:
        if is_ai_api(request.url.host):
            raise RealAiCallBlockedError(f"A test tried to call a real AI API: {request.url}")
        return await send(transport, request)

    return guarded_send


def refuse_ai_api_requests(send: Callable[..., Any]) -> Callable[..., Any]:

    def guarded_send(adapter: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        host = urlsplit(request.url).hostname or ""
        if is_ai_api(host):
            raise RealAiCallBlockedError(f"A test tried to call a real AI API: {request.url}")
        return send(adapter, request, *args, **kwargs)

    return guarded_send


def http_modules() -> list[ModuleType]:
    modules = [httpx]
    with suppress(ImportError):
        modules.append(importlib.import_module("httpx2"))
    return modules


@pytest.fixture(autouse=True)
def no_real_ai_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(AI_KEY_PREFIXES):
            monkeypatch.delenv(name)

    for module in http_modules():
        monkeypatch.setattr(
            module.HTTPTransport,
            "handle_request",
            refuse_ai_api(module.HTTPTransport.handle_request),
        )
        monkeypatch.setattr(
            module.AsyncHTTPTransport,
            "handle_async_request",
            refuse_ai_api_async(module.AsyncHTTPTransport.handle_async_request),
        )

    adapter = requests.adapters.HTTPAdapter
    monkeypatch.setattr(adapter, "send", refuse_ai_api_requests(adapter.send))


async def database_not_requested() -> AsyncSession:
    raise DatabaseNotRequestedError(
        "This test reached the database without the database fixture, so it would use the app's own data."
    )


async def no_tracing() -> Tracer:
    return NO_TRACER


@pytest.fixture(autouse=True)
def no_langfuse() -> Iterator[None]:
    app.dependency_overrides[get_tracer] = no_tracing
    yield
    app.dependency_overrides.pop(get_tracer, None)


@pytest.fixture(autouse=True)
def no_app_database() -> Iterator[None]:
    app.dependency_overrides[get_session] = database_not_requested
    yield
    app.dependency_overrides.pop(get_session, None)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def database() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(TEST_DATABASE_URL, poolclass=NullPool)

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def test_session() -> AsyncIterator[AsyncSession]:
        async with sessions() as session:
            yield session

    app.dependency_overrides[get_session] = test_session
    yield sessions
    app.dependency_overrides.pop(get_session, None)
    await engine.dispose()


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost") as async_client:
        yield async_client


CHUNKS = {
    "block-list.md:1": ("Block List › Create", "Create a Block List Data Type in the backoffice."),
    "block-list.md:2": ("Block List › Configure", "Add Element Types as blocks to the Block List."),
    "block-grid.md:1": ("Block Grid › Create", "Create a Block Grid layout with blocks."),
    "media.md:1": ("Media › Upload", "Upload media files to the media library."),
}


@pytest.fixture
async def chunks(database: async_sessionmaker[AsyncSession]) -> async_sessionmaker[AsyncSession]:
    async with database() as session:
        for number, (chunk_id, (header, body)) in enumerate(CHUNKS.items()):
            session.add(
                StoredChunk(
                    id=chunk_id,
                    url=f"https://docs.example/{chunk_id}",
                    title=header.split(" › ")[0],
                    trail=header.split(" › "),
                    text=f"{header}\n\n{body}",
                    tokens=10,
                    hash=chunk_id.ljust(64, "0")[:64],
                    model="voyage-4",
                    embedding=direction(number * 10),
                )
            )
        await session.commit()
    return database


@pytest.fixture(autouse=True)
def clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.pop(get_claude, None)
    app.dependency_overrides.pop(get_voyage, None)


@pytest.fixture
def use_claude(database: async_sessionmaker[AsyncSession]) -> FakeClaude:
    fake = FakeClaude(text="Create a Block List Data Type [1], then add blocks [2].")
    swap_claude(fake, database)
    return fake
