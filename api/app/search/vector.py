# Vector search
# Embeds the question with Voyage AI (input_type "query", the same voyage-4 model the chunks were stored with) and returns
# the nearest chunks by cosine distance (pgvector's <=> operator, through the HNSW index), each with its id, link, heading
# trail, text and similarity (1 − distance, so 1 is identical). Before any Voyage call it refuses an empty question or a limit
# above the HNSW candidate list (ef_search 40, which can't return more rows than that), returns nothing when no chunks are
# stored, and stops when the stored chunks were embedded with another model, because those distances would be meaningless.
# The three parts (model check, question embedding, nearest-chunk query) are separate so hybrid search can run the
# Voyage call at the same time as keyword search. The model check uses the Voyage client's embedding model, which is
# voyage-4 except in an eval experiment that compares another model.

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.tables import StoredChunk
from app.voyage import EMBEDDING_MODEL, VoyageClient

DEFAULT_LIMIT = 20

MAX_LIMIT = 40


class SearchModelError(Exception):
    pass


class VectorHit(BaseModel):
    id: str

    url: str

    trail: list[str]

    text: str

    similarity: float


def check_request(question: str, limit: int) -> str:
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"The limit must be between 1 and {MAX_LIMIT}.")
    return question


async def stored_models(session: AsyncSession) -> set[str]:
    return set(await session.scalars(select(StoredChunk.model).distinct()))


def question_model(voyage: VoyageClient | None) -> str:
    return voyage.embedding_model if voyage else EMBEDDING_MODEL


async def has_searchable_chunks(session: AsyncSession, model: str = EMBEDDING_MODEL) -> bool:
    models = await stored_models(session)
    if not models:
        return False
    if models != {model}:
        raise SearchModelError(
            f"The chunks were embedded with {', '.join(sorted(models))}, but questions use {model}. "
            "Run: python -m ingest.embed"
        )
    return True


async def embed_question(voyage: VoyageClient, question: str) -> list[float]:
    embedded = await voyage.embed([question], "query", "search")
    return embedded.vectors[0]


async def nearest_chunks(session: AsyncSession, vector: list[float], limit: int) -> list[VectorHit]:
    distance = StoredChunk.embedding.cosine_distance(vector)
    rows = await session.execute(
        select(
            StoredChunk.id,
            StoredChunk.url,
            StoredChunk.trail,
            StoredChunk.text,
            (1 - distance).label("similarity"),
        )
        .order_by(distance)
        .limit(limit)
    )
    return [
        VectorHit(
            id=row.id,
            url=row.url,
            trail=row.trail,
            text=row.text,
            similarity=float(row.similarity),
        )
        for row in rows
    ]


async def vector_search(
    session: AsyncSession, voyage: VoyageClient, question: str, limit: int = DEFAULT_LIMIT
) -> list[VectorHit]:
    question = check_request(question, limit)
    if not await has_searchable_chunks(session, question_model(voyage)):
        return []
    vector = await embed_question(voyage, question)
    return await nearest_chunks(session, vector, limit)
