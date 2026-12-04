# Eval metrics
# Pure functions that turn one eval run's results into numbers. Retrieval: a hit is a result whose docs page (the URL
# without its #anchor) is one of the question's expected pages; hit rate @k is the share of answerable questions with a hit
# in the top k, and MRR (Mean Reciprocal Rank) averages 1 / rank of the first hit (0 when there is none). Both are measured
# after reranking (top 5, what Claude reads) and before it (hybrid top 20), so a page that search found but rerank dropped
# shows up as the gap. Not-covered questions count as right when no chunk passes the rerank cut-off. Answers: whether the
# app answered or said "I don't know", the share of cited sources that are expected pages, cost and timing. summarize()
# gives the totals and worst() the questions most worth a look, judged-wrong answers first. With the judge (full mode),
# each result also has a verdict (correct, partly, wrong or error) and its reason, and the totals add the verdict rates.
# In agent mode, each result also records how many searches the agent ran and the docs pages they found.

from statistics import mean, median

from pydantic import BaseModel


class QuestionResult(BaseModel):
    id: str

    type: str

    question: str

    expected: str = ""

    expected_pages: list[str]

    top5: list[str]

    top20: list[str]

    top5_scores: list[float | None]

    rank5: int | None

    rank20: int | None

    answered: bool | None = None

    dont_know: str | None = None

    cited_pages: list[str] = []

    cost_usd: float = 0.0

    total_ms: float | None = None

    first_token_ms: float | None = None

    answer: str | None = None

    error: str | None = None

    verdict: str | None = None

    judge_reason: str | None = None

    searches: int | None = None

    agent_pages: list[str] = []

    judge_cost_usd: float = 0.0


def page_of(url: str) -> str:
    return url.partition("#")[0].rstrip("/")


def first_hit_rank(urls: list[str], expected_pages: set[str]) -> int | None:
    for rank, url in enumerate(urls, start=1):
        if page_of(url) in expected_pages:
            return rank
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 1 / rank if rank else 0.0


def cited_expected_share(result: QuestionResult) -> float | None:
    if not result.cited_pages:
        return None
    expected = set(result.expected_pages)
    return sum(page in expected for page in result.cited_pages) / len(result.cited_pages)


def is_right(result: QuestionResult) -> bool:
    if result.type == "not-covered":
        if result.answered is None:
            return not result.top5
        return not result.answered
    return result.rank5 is not None and (result.answered is not False)


def rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def average(values: list[float]) -> float | None:
    return round(mean(values), 3) if values else None


def summarize(results: list[QuestionResult]) -> dict[str, float | int | None]:
    answerable = [result for result in results if result.type != "not-covered"]
    not_covered = [result for result in results if result.type == "not-covered"]
    timed = [result.total_ms for result in results if result.total_ms is not None]
    first = [result.first_token_ms for result in results if result.first_token_ms is not None]
    judged = [result for result in results if result.verdict in {"correct", "partly", "wrong"}]
    shares = [share for result in answerable if (share := cited_expected_share(result)) is not None]
    return {
        "questions": len(results),
        "answerable": len(answerable),
        "hit_rate_at_5": rate([result.rank5 is not None for result in answerable]),
        "mrr_at_5": average([reciprocal_rank(result.rank5) for result in answerable]),
        "hit_rate_at_20": rate([result.rank20 is not None for result in answerable]),
        "mrr_at_20": average([reciprocal_rank(result.rank20) for result in answerable]),
        "not_covered_refused": rate([is_right(result) for result in not_covered]),
        "answered": rate([bool(result.answered) for result in answerable])
        if any(result.answered is not None for result in answerable)
        else None,
        "cited_expected": average(shares),
        "judged": len(judged),
        "correct": rate([result.verdict == "correct" for result in judged]),
        "partly": rate([result.verdict == "partly" for result in judged]),
        "wrong": rate([result.verdict == "wrong" for result in judged]),
        "judge_errors": sum(result.verdict == "error" for result in results),
        "cost_usd": round(sum(result.cost_usd for result in results), 6),
        "judge_cost_usd": round(sum(result.judge_cost_usd for result in results), 6),
        "median_ms": round(median(timed), 1) if timed else None,
        "median_first_token_ms": round(median(first), 1) if first else None,
    }


def badness(result: QuestionResult) -> tuple[float, float]:
    if result.verdict == "wrong":
        return (3.0, 0.0)
    if result.type == "not-covered":
        return (0.0 if is_right(result) else 1.0, 0.0)
    missed = 1.0 if result.rank5 is None else 0.0
    return (missed + (1 - reciprocal_rank(result.rank5)), 1 - reciprocal_rank(result.rank20))


def worst(results: list[QuestionResult], count: int = 5) -> list[QuestionResult]:
    scored = [result for result in results if badness(result) > (0.0, 0.0)]
    return sorted(scored, key=badness, reverse=True)[:count]
