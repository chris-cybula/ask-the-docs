# Hybrid search
# Runs keyword search and the Voyage question embedding at the same time (asyncio.gather), takes the top 30 from each search
# and merges them with RRF (Reciprocal Rank Fusion): every chunk scores 1 / (60 + rank) in each list it appears in, summed,
# so only ranks matter and keyword and vector scores never need to share a scale. A chunk found by both searches beats one
# found by only one, and ties go to the better single rank. If vector search fails (Voyage down, no key, chunks from another
# model) the keyword results come back on their own with a note saying why; if either search finds nothing, the other's
# results come back as they are. A keyword failure means the database is down, so that error goes up to the API.
# Also builds the same result shape for keyword-only and vector-only search, so /search can compare all three modes.
# When a trace is passed, keyword search, the question embedding and the merge are each a traced step. An eval run can
# pass the question's vector in (question_vector, for hybrid and vector-only search) after embedding all its questions in
# one Voyage call.
# found and timings (milliseconds per step) are only filled by the full search, for the chat screen's pipeline line.
# closest is only filled by reranking: the best chunks that scored under the threshold, for "I don't know" links.

import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.search.keyword import KeywordHit, keyword_search
from app.search.vector import (
    DEFAULT_LIMIT,
    SearchModelError,
    check_request,
    embed_question,
    has_searchable_chunks,
    nearest_chunks,
    question_model,
)
from app.tables import StoredChunk
from app.tracing.tracer import NO_TRACE, Trace
from app.voyage import VoyageClient, VoyageError

RRF_K = 60

EACH_LIMIT = 30

SearchMode = Literal["vector", "keyword", "hybrid", "rerank"]

logger = logging.getLogger(__name__)


class SearchUnavailableError(Exception):
    pass


VECTOR_ERRORS = (VoyageError, SearchModelError, SearchUnavailableError)


class SearchHit(BaseModel):
    id: str

    url: str

    trail: list[str]

    text: str

    score: float

    keyword_rank: int | None = None

    vector_rank: int | None = None

    rerank_score: float | None = None


class SearchResult(BaseModel):
    hits: list[SearchHit]

    fallback: str | None = None

    closest: list[SearchHit] = []

    found: int = 0

    timings: dict[str, float] = {}


@dataclass(frozen=True)
class Fused:
    chunk_id: str

    score: float

    ranks: dict[str, int]


def rrf_merge(rankings: dict[str, list[str]], k: int = RRF_K) -> list[Fused]:
    scores: defaultdict[str, float] = defaultdict(float)
    ranks: defaultdict[str, dict[str, int]] = defaultdict(dict)
    for name, chunk_ids in rankings.items():
        for rank, chunk_id in enumerate(chunk_ids, start=1):
            if name in ranks[chunk_id]:
                continue
            scores[chunk_id] += 1 / (k + rank)
            ranks[chunk_id][name] = rank
    fused = [Fused(chunk_id, scores[chunk_id], ranks[chunk_id]) for chunk_id in scores]
    return sorted(fused, key=lambda item: (-item.score, min(item.ranks.values()), item.chunk_id))


async def load_hits(session: AsyncSession, fused: list[Fused]) -> list[SearchHit]:
    if not fused:
        return []
    rows = await session.execute(
        select(StoredChunk.id, StoredChunk.url, StoredChunk.trail, StoredChunk.text).where(
            StoredChunk.id.in_([item.chunk_id for item in fused])
        )
    )
    by_id = {row.id: row for row in rows}
    return [
        SearchHit(
            id=item.chunk_id,
            url=by_id[item.chunk_id].url,
            trail=by_id[item.chunk_id].trail,
            text=by_id[item.chunk_id].text,
            score=item.score,
            keyword_rank=item.ranks.get("keyword"),
            vector_rank=item.ranks.get("vector"),
        )
        for item in fused
        if item.chunk_id in by_id
    ]


async def embed_for_search(voyage: VoyageClient | None, question: str) -> list[float]:
    if voyage is None:
        raise SearchUnavailableError("VOYAGE_API_KEY isn't set.")
    return await embed_question(voyage, question)


async def keyword_only(session: AsyncSession, question: str, limit: int) -> SearchResult:
    question = check_request(question, limit)
    found = await keyword_search(session, question, limit)
    fused = [
        Fused(hit.chunk_id, hit.score, {"keyword": rank}) for rank, hit in enumerate(found, start=1)
    ]
    return SearchResult(hits=await load_hits(session, fused))


async def vector_only(
    session: AsyncSession,
    voyage: VoyageClient | None,
    question: str,
    limit: int,
    question_vector: list[float] | None = None,
) -> SearchResult:
    question = check_request(question, limit)
    if not await has_searchable_chunks(session, question_model(voyage)):
        return SearchResult(hits=[])
    vector = question_vector or await embed_for_search(voyage, question)
    found = await nearest_chunks(session, vector, limit)
    return SearchResult(
        hits=[
            SearchHit(
                id=hit.id,
                url=hit.url,
                trail=hit.trail,
                text=hit.text,
                score=hit.similarity,
                vector_rank=rank,
            )
            for rank, hit in enumerate(found, start=1)
        ]
    )


def top_ids(chunk_ids: list[str], count: int = 10) -> list[str]:
    return chunk_ids[:count]


async def hybrid_search(
    session: AsyncSession,
    voyage: VoyageClient | None,
    question: str,
    limit: int = DEFAULT_LIMIT,
    trace: Trace = NO_TRACE,
    question_vector: list[float] | None = None,
) -> SearchResult:
    question = check_request(question, limit)
    try:
        if not await has_searchable_chunks(session, question_model(voyage)):
            return SearchResult(hits=[])
        vector_error: Exception | None = None
    except SearchModelError as error:
        vector_error = error

    async def keyword_side() -> list[KeywordHit]:
        with trace.step("keyword", input={"question": question, "limit": EACH_LIMIT}) as step:
            found = await keyword_search(session, question, EACH_LIMIT)
            step.update(
                output={"found": len(found), "top": top_ids([hit.chunk_id for hit in found])}
            )
            return found

    async def vector_side() -> list[float]:
        with trace.step("vector", as_type="embedding", input={"question": question}) as step:
            if vector_error is not None:
                raise vector_error
            vector = question_vector or await embed_for_search(voyage, question)
            step.update(output={"dimensions": len(vector)})
            return vector

    keyword_result, vector_result = await asyncio.gather(
        keyword_side(), vector_side(), return_exceptions=True
    )
    if isinstance(keyword_result, BaseException):
        raise keyword_result
    if isinstance(vector_result, BaseException) and not isinstance(vector_result, VECTOR_ERRORS):
        raise vector_result

    with trace.step("hybrid", input={"rrf_k": RRF_K, "each_limit": EACH_LIMIT}) as step:
        rankings = {"keyword": [hit.chunk_id for hit in keyword_result]}
        fallback = None
        if isinstance(vector_result, BaseException):
            fallback = f"Keyword results only: vector search failed ({vector_result})"
            logger.warning("Hybrid search fell back to keyword search: %s", vector_result)
        else:
            nearest = await nearest_chunks(session, vector_result, EACH_LIMIT)
            rankings["vector"] = [hit.id for hit in nearest]
        fused = rrf_merge(rankings)[:limit]
        step.update(
            output={
                "merged": len(fused),
                "top": [{"id": item.chunk_id, "ranks": item.ranks} for item in fused[:10]],
                "fallback": fallback,
            }
        )
        return SearchResult(hits=await load_hits(session, fused), fallback=fallback)
