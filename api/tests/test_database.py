# Tests: database health and pgvector
# The database check reports the pgvector version, vector distance works, a missing extension
# or a stopped Postgres gives 503, and tests can't reach the app's own database by mistake.

import re
from collections.abc import AsyncIterator

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.db import get_session
from app.main import app
from tests.safety import DatabaseNotRequestedError

pytestmark = pytest.mark.anyio

UNREACHABLE_DATABASE_URL = "postgresql+asyncpg://docs:docs@127.0.0.1:1/ask_the_docs"


async def test_database_health_reports_pgvector(
    client: AsyncClient, database: async_sessionmaker[AsyncSession]
) -> None:
    response = await client.get("/health/database")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert re.fullmatch(r"\d+\.\d+\.\d+", body["pgvector"])


async def test_vector_distance_works(database: async_sessionmaker[AsyncSession]) -> None:
    async with database() as session:
        distance = await session.scalar(text("SELECT '[1,2,3]'::vector <-> '[1,2,5]'::vector"))

    assert distance == 2.0


async def test_missing_pgvector_gives_503(
    client: AsyncClient, database: async_sessionmaker[AsyncSession]
) -> None:
    async with database() as session:
        await session.execute(text("DROP EXTENSION vector CASCADE"))
        await session.commit()

    response = await client.get("/health/database")

    assert response.status_code == 503
    assert "alembic upgrade head" in response.json()["detail"]


@pytest.fixture
async def unreachable_database() -> AsyncIterator[None]:
    engine = create_async_engine(UNREACHABLE_DATABASE_URL, poolclass=NullPool)
    sessions = async_sessionmaker(engine)

    async def unreachable_session() -> AsyncIterator[AsyncSession]:
        async with sessions() as session:
            yield session

    app.dependency_overrides[get_session] = unreachable_session
    yield
    await engine.dispose()


async def test_stopped_database_gives_503(client: AsyncClient, unreachable_database: None) -> None:
    response = await client.get("/health/database")

    assert response.status_code == 503
    assert "Is Postgres running?" in response.json()["detail"]


async def test_tests_without_the_database_fixture_cant_reach_the_database(
    client: AsyncClient,
) -> None:
    with pytest.raises(DatabaseNotRequestedError):
        await client.get("/health/database")
