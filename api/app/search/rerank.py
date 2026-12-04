# Reranking and the full search pipeline
# search() runs hybrid search for the top 20 chunks, sends them to Voyage's rerank-3 (a cross-encoder that reads the question
# and each chunk together) and keeps the 5 best in the reranker's order, each with its relevance score from 0 to 1.
# Chunks scoring under 0.55 are dropped, so an off-topic question can end with no chunks at all (the best 5 dropped ones are
# kept as closest, so "I don't know" can still point at the nearest pages); the threshold sits between
# the best off-topic score (0.46) and the weakest chunk worth keeping for a real question (0.64) in a test on the real docs.
# If reranking fails (Voyage down, budget reached, no key), the hybrid order is kept, cut to 5, with a note and a log line.
# search() also reports how many chunks hybrid search found and how long each step took, for the chat screen.
# When a trace is passed, reranking is a traced step with the kept and closest chunks and their scores.

import logging
from time import perf_counter

from sqlalchemy.ext.asyncio import AsyncSession

from app.search.hybrid import SearchHit, SearchResult, hybrid_search
from app.tracing.tracer import NO_TRACE, Trace
from app.voyage import VoyageClient, VoyageError

RERANK_CANDIDATES = 20

RERANK_KEEP = 5

RERANK_THRESHOLD = 0.55

CLOSEST_KEEP = 5

logger = logging.getLogger(__name__)


async def rerank_hits(
    voyage: VoyageClient | None,
    question: str,
    hits: list[SearchHit],
    keep: int = RERANK_KEEP,
    threshold: float = RERANK_THRESHOLD,
    trace: Trace = NO_TRACE,
) -> SearchResult:
    with trace.step(
        "rerank", input={"candidates": len(hits), "keep": keep, "threshold": threshold}
    ) as step:
        result = await rerank_scored(voyage, question, hits, keep, threshold)
        step.update(
            output={
                "kept": [{"id": hit.id, "score": hit.rerank_score} for hit in result.hits],
                "closest": [{"id": hit.id, "score": hit.rerank_score} for hit in result.closest],
                "fallback": result.fallback,
            }
        )
        return result


async def rerank_scored(
    voyage: VoyageClient | None,
    question: str,
    hits: list[SearchHit],
    keep: int,
    threshold: float,
) -> SearchResult:
    if not hits:
        return SearchResult(hits=[])
    if voyage is None:
        return SearchResult(
            hits=hits[:keep], fallback="Hybrid order: reranking skipped (VOYAGE_API_KEY isn't set)"
        )
    try:
        reranked = await voyage.rerank(question, [hit.text for hit in hits], "rerank")
    except VoyageError as error:
        logger.warning("Reranking failed, keeping the hybrid order: %s", error)
        return SearchResult(hits=hits[:keep], fallback=f"Hybrid order: reranking failed ({error})")
    scored = [
        (hits[index].model_copy(update={"rerank_score": score}), score)
        for index, score in reranked.scores
    ]
    kept = [hit for hit, score in scored if score >= threshold]
    below = [hit for hit, score in scored if score < threshold]
    return SearchResult(hits=kept[:keep], closest=below[:CLOSEST_KEEP])


async def search(
    session: AsyncSession,
    voyage: VoyageClient | None,
    question: str,
    keep: int = RERANK_KEEP,
    trace: Trace = NO_TRACE,
) -> SearchResult:
    started = perf_counter()
    found = await hybrid_search(session, voyage, question, RERANK_CANDIDATES, trace)
    searched = perf_counter()
    reranked = await rerank_hits(voyage, question, found.hits, keep, trace=trace)
    notes = [note for note in (found.fallback, reranked.fallback) if note]
    return SearchResult(
        hits=reranked.hits,
        fallback="; ".join(notes) or None,
        closest=reranked.closest,
        found=len(found.hits),
        timings={
            "search": milliseconds(searched - started),
            "rerank": milliseconds(perf_counter() - searched),
        },
    )


def milliseconds(seconds: float) -> float:
    return round(seconds * 1000, 1)
