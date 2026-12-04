# Tests: experiment indexes
# An experiment schema name must look like exp_<name>, so it can't inject SQL into the search path; an experiment's chunks
# table is a copy of the app's (same columns, keyword index and vector index) in its own schema; chunks saved there with
# another embedding model never touch the app's chunks; and keyword and vector search through the experiment's
# connections find only the experiment's chunks.

from collections.abc import AsyncIterator

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.db import check_schema, connect_args
from app.search.hybrid import keyword_only
from app.search.vector import has_searchable_chunks, nearest_chunks
from app.tables import StoredChunk
from ingest.chunk import Chunk
from ingest.embed import create_experiment_table, plan_embedding, save_batch
from tests.conftest import TEST_DATABASE_URL
from tests.fake_voyage import direction

pytestmark = pytest.mark.anyio

SCHEMA = "exp_test_lite"


@pytest.mark.parametrize("name", ["exp_chunks_250", "exp_voyage_4_lite"])
def test_an_experiment_schema_name_is_accepted(name: str) -> None:
    assert check_schema(name) == name


@pytest.mark.parametrize(
    "name", ["public", "exp-chunks", "exp_x; DROP TABLE chunks", "EXP_A", "exp_"]
)
def test_any_other_schema_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="exp_chunks_250"):
        check_schema(name)


@pytest.fixture
async def experiment(
    chunks: async_sessionmaker[AsyncSession],
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    async with chunks.begin() as session:
        await session.execute(text(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE"))
    await create_experiment_table(chunks, SCHEMA)
    engine = create_async_engine(
        TEST_DATABASE_URL, poolclass=NullPool, connect_args=connect_args(SCHEMA)
    )
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()
    async with chunks.begin() as session:
        await session.execute(text(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE"))


def chunk(number: int) -> Chunk:
    return Chunk(
        id=f"lite.md:{number}",
        url="https://docs.example/lite.md",
        title="Lite",
        trail=["Lite", "Settings"],
        text=f"Lite › Settings\n\nModelsBuilder setting number {number}.",
        tokens=10,
        hash=str(number).ljust(64, "0"),
    )


async def test_an_experiment_keeps_its_own_chunks(
    chunks: async_sessionmaker[AsyncSession],
    experiment: async_sessionmaker[AsyncSession],
) -> None:
    new = [chunk(1), chunk(2)]
    async with experiment() as session:
        plan = await plan_embedding(session, new, "voyage-4-lite")
    async with experiment.begin() as session:
        await save_batch(session, new, [direction(5), direction(50)], "voyage-4-lite")

    assert len(plan.to_embed) == 2
    async with chunks() as session:
        app_models = set(await session.scalars(select(StoredChunk.model).distinct()))
        app_count = await session.scalar(select(func.count()).select_from(StoredChunk))
    assert (app_models, app_count) == ({"voyage-4"}, 4)
    async with experiment() as session:
        assert await has_searchable_chunks(session, "voyage-4-lite")
        nearest = await nearest_chunks(session, direction(5), 5)
        keyword = await keyword_only(session, "ModelsBuilder setting", 5)
    assert [hit.id for hit in nearest] == ["lite.md:1", "lite.md:2"]
    assert {hit.id for hit in keyword.hits} == {"lite.md:1", "lite.md:2"}
