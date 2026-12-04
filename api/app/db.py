# Database connection
# One async engine per database URL, and one session per API request. An eval experiment can ask for an engine whose
# connections look in its own schema first (search_path "<schema>, public"), so its chunks table, with other chunk sizes
# or another embedding model, is searched instead of the app's, while every other table still comes from public.

import re
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import Settings, get_settings

EXPERIMENT_SCHEMA = re.compile(r"exp_[a-z0-9_]{1,40}")


def check_schema(schema: str) -> str:
    if not EXPERIMENT_SCHEMA.fullmatch(schema):
        raise ValueError(
            f"An experiment schema must look like exp_chunks_250 (lowercase), not {schema!r}."
        )
    return schema


def connect_args(schema: str | None) -> dict[str, object]:
    if schema is None:
        return {}
    return {"server_settings": {"search_path": f"{check_schema(schema)}, public"}}


@lru_cache
def get_engine(database_url: str, schema: str | None = None) -> AsyncEngine:
    return create_async_engine(database_url, pool_pre_ping=True, connect_args=connect_args(schema))


@lru_cache
def get_sessionmaker(
    database_url: str, schema: str | None = None
) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(database_url, schema), expire_on_commit=False)


async def get_session(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker(settings.database_url)() as session:
        yield session
