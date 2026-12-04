# LangChain eval: .venv-langchain\Scripts\python.exe -m experiments.langchain_eval
# Runs the eval questions through the LangChain search (experiments/langchain_search.py) and scores them exactly like a
# retrieval-only run of evals/run.py: top 20 before rerank and top 5 after, hit rate and MRR (Mean Reciprocal Rank), and
# "I don't know" for the not-covered questions (nothing kept above the 0.55 rerank score). It saves the run in evals/runs/
# as experiment "langchain", so evals/compare.py lines it up with the app's retrieval baseline. Voyage only, inside its
# free tokens: one question embedding and one rerank call per question. LangChain's Voyage client has no pacer, so the
# runner waits between questions (--pause, 65 seconds by default) to stay under the free tier's 3 requests and 10,000
# tokens a minute, and waits a minute and tries once more when Voyage still says the limit was reached.

import argparse
import asyncio
import sys
from pathlib import Path
from time import perf_counter

from langchain_postgres import PGEngine
from voyageai.error import RateLimitError, VoyageError

from app.config import Settings, get_settings
from app.db import get_sessionmaker
from evals.metrics import QuestionResult, first_hit_rank, page_of, summarize
from evals.questions import EvalQuestion, load_questions
from evals.run import Experiment, report, save
from experiments.langchain_search import Found, LangChainSearch, build, score_of, voyage_parts

LANGCHAIN = Experiment(search="langchain")

PAUSE_SECONDS = 65.0

RATE_LIMIT_WAIT = 60.0


def scored(item: EvalQuestion, found: Found, started: float) -> QuestionResult:
    expected = {page_of(url) for url in item.sources}
    top5 = [str(document.metadata["url"]) for document in found.kept]
    top20 = [str(document.metadata["url"]) for document in found.candidates]
    return QuestionResult(
        id=item.id,
        type=item.type,
        question=item.question,
        expected=item.expected,
        expected_pages=sorted(expected),
        top5=top5,
        top20=top20,
        top5_scores=[score_of(document) for document in found.kept],
        rank5=first_hit_rank(top5, expected),
        rank20=first_hit_rank(top20, expected),
        total_ms=round((perf_counter() - started) * 1000, 1),
    )


def failed(item: EvalQuestion, error: Exception) -> QuestionResult:
    return QuestionResult(
        id=item.id,
        type=item.type,
        question=item.question,
        expected_pages=sorted({page_of(url) for url in item.sources}),
        top5=[],
        top20=[],
        top5_scores=[],
        rank5=None,
        rank20=None,
        error=str(error),
    )


async def run_question(search: LangChainSearch, item: EvalQuestion) -> QuestionResult:
    started = perf_counter()
    try:
        try:
            found = await search.search(item.question)
        except RateLimitError:
            await asyncio.sleep(RATE_LIMIT_WAIT)
            found = await search.search(item.question)
    except VoyageError as error:
        return failed(item, error)
    return scored(item, found, started)


async def run(limit: int | None, settings: Settings, pause: float) -> Path:
    if settings.voyage_api_key is None:
        sys.exit(
            "VOYAGE_API_KEY isn't set: the LangChain search needs Voyage for embeddings and rerank."
        )
    questions = load_questions()[:limit] if limit else load_questions()
    sessions = get_sessionmaker(settings.database_url)
    engine = PGEngine.from_connection_string(settings.database_url)
    embeddings, reranker = voyage_parts(settings.voyage_api_key.get_secret_value())
    search = await build(engine, sessions, embeddings, reranker)
    results: list[QuestionResult] = []
    for number, item in enumerate(questions):
        if number:
            await asyncio.sleep(pause)
        result = await run_question(search, item)
        results.append(result)
        mark = "✓" if result.rank5 else ("–" if item.type == "not-covered" else "✗")
        print(f"  {mark} {item.id} {item.question[:70]}")
    await engine.close()
    summary = summarize(results)
    report(summary, results, [])
    return save("retrieval", summary, results, [], settings, LANGCHAIN)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.langchain_eval",
        description="Run the eval questions through the LangChain search (Voyage only, free tokens).",
    )
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument(
        "--pause", type=float, default=PAUSE_SECONDS, help="seconds between questions"
    )
    args = parser.parse_args(argv)
    count = args.limit or len(load_questions())
    print(
        f"LangChain eval: {count} questions, 2 Voyage calls each, about "
        f"{round(count * args.pause / 60)} minutes at the free tier's limits."
    )
    path = asyncio.run(run(args.limit, get_settings(), args.pause))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
