# Eval runner: python -m evals.run
# Runs the eval questions through the app and measures them. Mode "retrieval" (the default) needs Voyage only, inside its
# free tokens: it embeds every question in one batched call, then runs hybrid search and the reranker for each one and
# records the top 20 (before rerank) and top 5 (after) to measure hit rate and MRR. Mode "full" also has Claude answer
# each question through the same prompt and checks as the app (streamed, to time the first token), records cost, time and
# citations, has the judge (evals/judge.py) grade each answer against the expected answer, and runs the 15 injection
# cases with their pass/fail scorer; it costs real money, so it prints its estimate and
# stops unless --yes is given. Every run is saved as JSON in evals/runs/ with the git commit, prompt version, models and
# settings, and ends with a short report: the totals and the worst 5 questions.
# Experiment switches change one thing at a time against the baseline: --search vector or keyword instead of hybrid, and
# --no-rerank to send the top 5 of search straight to Claude (no reranker, so no rerank call and no score cut-off),
# --index to search an experiment schema's chunks (other chunk sizes or another embedding model, built with ingest.chunk and
# ingest.embed) with --embed-model for the questions, --answer-model claude-sonnet-5-5 to answer with Sonnet, and --agent to
# answer in agent mode (app/answer/agent.py: Claude runs up to 4 searches of its own; search metrics still come from the
# plain search, and each result records how many searches the agent ran; a search that fell back without Voyage fails the
# question, as in plain runs). --agent needs --mode full, can't be combined with --search or --no-rerank (the agent always
# searches hybrid with rerank) and skips the injection cases, which test the plain pipeline. --only q41,q42 runs just those
# questions, without the injection cases, e.g. the two-page questions for the agent. The
# switches are saved with the run and added to its file name, and evals/compare.py lines the runs up against the baseline.
# Keyword search embeds no questions, so --search keyword --no-rerank in retrieval mode makes no Voyage or Claude call and
# needs no key: the free CI eval runs it on chunks loaded with ingest.embed --text-only. --min hit_rate_at_5=0.8 (any
# summary metric, repeatable) fails the run with exit code 1 when a total ends below it, after the run is saved, and
# --runs-dir saves the run in another folder (CI uploads that folder).
# A search or rerank that falls back (keyword results only, or no reranker) fails that question instead of being scored.
# The Voyage and Claude budget guards still apply, so a run can never pass them; reaching a budget stops the run. Answers
# from eval runs are not saved in the answers table and are not traced. An answer that opens with the not-covered sentence
# counts as "I don't know" even when it goes on to cite what the docs do say.

import argparse
import asyncio
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
from anthropic import AsyncAnthropic
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.agent import MAX_SEARCHES, run_agent
from app.answer.answer import (
    Answer,
    Pipeline,
    Prepared,
    answer_request,
    dont_know,
    finish,
)
from app.answer.dont_know import is_junk, said_not_covered
from app.answer.prompt import ANSWER_MAX_TOKENS, ANSWER_MODEL, PROMPT_VERSION
from app.claude import ClaudeBudgetError, ClaudeClient, ClaudeError, ClaudeReply
from app.config import Settings, get_settings
from app.db import check_schema, get_sessionmaker
from app.search.hybrid import (
    RRF_K,
    SearchHit,
    SearchResult,
    hybrid_search,
    keyword_only,
    vector_only,
)
from app.search.rerank import RERANK_CANDIDATES, RERANK_KEEP, RERANK_THRESHOLD, rerank_hits
from app.search.vector import SearchModelError
from app.voyage import (
    EMBEDDING_MODEL,
    EMBEDDING_MODELS,
    RERANK_MODEL,
    Pacer,
    VoyageBudgetError,
    VoyageClient,
    VoyageError,
)
from evals.injection import CaseResult, InjectionCase, load_cases, poisoned_hit, score
from evals.judge import JUDGE_MODEL, JUDGE_VERSION, judge
from evals.metrics import QuestionResult, first_hit_rank, page_of, summarize, worst
from evals.questions import EvalQuestion, load_questions

RUNS_DIR = Path(__file__).resolve().parent / "runs"

EMBED_BATCH = 128

TYPICAL_ANSWER_USD = 0.0006

WORST_ANSWER_USD = 0.0015

CLAUDE_TIMEOUT = 60.0

TYPICAL_JUDGE_USD = 0.006

WORST_JUDGE_USD = 0.03

BudgetErrors = (VoyageBudgetError, ClaudeBudgetError)

SEARCH_MODES = ("hybrid", "vector", "keyword")


ANSWER_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5")

ANSWER_PRICE_RATIO = {"claude-haiku-5-5": 1, "claude-sonnet-5-5": 20}


@dataclass(frozen=True)
class Experiment:
    search: str = "hybrid"

    rerank: bool = True

    index: str | None = None

    embed_model: str = EMBEDDING_MODEL

    answer_model: str = ANSWER_MODEL

    agent: bool = False

    @property
    def label(self) -> str:
        if self.search == "hybrid":
            parts = []
        elif self.search == "langchain":
            parts = ["langchain"]
        else:
            parts = [f"{self.search}-only"]
        if not self.rerank:
            parts.append("no-rerank")
        if self.index:
            parts.append(self.index.removeprefix("exp_").replace("_", "-"))
        if self.embed_model != EMBEDDING_MODEL and self.embed_model not in parts:
            parts.append(self.embed_model)
        if self.answer_model != ANSWER_MODEL:
            parts.append(self.answer_model.removeprefix("claude-").replace("-5-5", ""))
        if self.agent:
            parts.append("agent")
        return "-".join(parts) or "baseline"


DEFAULT = Experiment()

FLOOR_METRICS = tuple(summarize([]))


def embeds_questions(experiment: Experiment) -> bool:
    return experiment.search != "keyword"


def needs_voyage(experiment: Experiment) -> bool:
    return embeds_questions(experiment) or experiment.rerank or experiment.agent


def require_voyage(voyage: VoyageClient | None) -> VoyageClient:
    if voyage is None:
        raise VoyageError("This step needs Voyage, but the run was started without it.")
    return voyage


def git_commit() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}{'-dirty' if dirty else ''}"


def estimate(
    mode: str, questions: int, cases: int, settings: Settings, experiment: Experiment = DEFAULT
) -> list[str]:
    reranks = (questions + (cases if mode == "full" else 0)) if experiment.rerank else 0
    texts = questions + (cases if mode == "full" else 0)
    embeds = -(-texts // EMBED_BATCH) if embeds_questions(experiment) else 0
    agent_searches = questions * MAX_SEARCHES if experiment.agent and mode == "full" else 0
    minutes = reranks + embeds + agent_searches
    if needs_voyage(experiment):
        lines = [
            f"Voyage: {embeds} embedding call(s) + {reranks} rerank calls, free tokens "
            f"(about {reranks * 9_000:,} tokens of the 200M allowance).",
            f"Time: about {minutes} minutes at the free tier's limits "
            f"({settings.voyage_requests_per_minute} requests and "
            f"{settings.voyage_tokens_per_minute:,} tokens a minute: about one rerank a minute).",
        ]
    else:
        lines = ["Voyage: none (keyword search without the reranker), so no key is needed."]
    if agent_searches:
        lines.append(
            f"Agent: up to {agent_searches} more searches (an embedding and a rerank call each), "
            f"up to {MAX_SEARCHES + 1} Claude calls a question."
        )
    if mode == "full":
        answers = questions * (MAX_SEARCHES + 1 if experiment.agent else 1) + cases
        ratio = ANSWER_PRICE_RATIO[experiment.answer_model]
        lines.append(
            f"Claude: up to {answers} answer calls with {experiment.answer_model}, about "
            f"${answers * TYPICAL_ANSWER_USD * ratio:.2f} "
            f"(at most ${answers * WORST_ANSWER_USD * ratio:.2f})."
        )
        lines.append(
            f"Judge: {questions} calls with {JUDGE_MODEL}, about ${questions * TYPICAL_JUDGE_USD:.2f} "
            f"(at most ${questions * WORST_JUDGE_USD:.2f})."
        )
    else:
        lines.append("Claude: none (retrieval only).")
    return lines


async def embed_all(voyage: VoyageClient, texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        embedded = await voyage.embed(texts[start : start + EMBED_BATCH], "query", "eval")
        vectors.extend(embedded.vectors)
    return vectors


async def search(
    session: AsyncSession,
    voyage: VoyageClient | None,
    question: str,
    vector: list[float],
    experiment: Experiment,
) -> SearchResult:
    if experiment.search == "keyword":
        return await keyword_only(session, question, RERANK_CANDIDATES)
    if experiment.search == "vector":
        return await vector_only(
            session, require_voyage(voyage), question, RERANK_CANDIDATES, question_vector=vector
        )
    return await hybrid_search(
        session, require_voyage(voyage), question, RERANK_CANDIDATES, question_vector=vector
    )


async def retrieve(
    sessions: async_sessionmaker[AsyncSession],
    voyage: VoyageClient | None,
    question: str,
    vector: list[float],
    experiment: Experiment = DEFAULT,
) -> tuple[list[SearchHit], list[SearchHit], Pipeline]:
    started = perf_counter()
    async with sessions() as session:
        found = await search(session, voyage, question, vector, experiment)
    if found.fallback:
        raise VoyageError(found.fallback)
    searched = perf_counter()
    if experiment.rerank:
        reranked = await rerank_hits(require_voyage(voyage), question, found.hits, RERANK_KEEP)
        if reranked.fallback:
            raise VoyageError(reranked.fallback)
        kept = reranked.hits
    else:
        kept = found.hits[:RERANK_KEEP]
    pipeline = Pipeline(
        found=len(found.hits),
        kept=len(kept),
        threshold=RERANK_THRESHOLD if experiment.rerank else 0.0,
        search_ms=round((searched - started) * 1000, 1),
        rerank_ms=round((perf_counter() - searched) * 1000, 1),
    )
    return found.hits, kept, pipeline


async def answer(
    claude: ClaudeClient,
    question: str,
    hits: list[SearchHit],
    pipeline: Pipeline,
    model: str = ANSWER_MODEL,
) -> tuple[Answer, float | None]:
    if not hits:
        return dont_know("below_threshold", question, [], [], pipeline=pipeline), None
    started = perf_counter()
    first_token: float | None = None
    reply: ClaudeReply | None = None
    request = answer_request(question, hits)
    request["purpose"] = "eval"
    request["model"] = model
    async for item in claude.stream(**request):
        if isinstance(item, ClaudeReply):
            reply = item
        elif first_token is None:
            first_token = round((perf_counter() - started) * 1000, 1)
    if reply is None:
        raise ClaudeError("Claude's stream ended without a final message.")
    return finish(question, Prepared(hits=hits, notes=[], pipeline=pipeline), reply), first_token


def answered_fields(result: QuestionResult, reply: Answer, first_token: float | None) -> None:
    result.answered = reply.dont_know is None and not said_not_covered(reply.answer)
    result.dont_know = reply.dont_know
    result.answer = reply.answer
    result.cited_pages = [page_of(source.url) for source in reply.sources if source.cited]
    result.cost_usd = reply.usage.cost_usd if reply.usage else 0.0
    result.first_token_ms = first_token


async def run_question(
    item: EvalQuestion,
    vector: list[float],
    sessions: async_sessionmaker[AsyncSession],
    voyage: VoyageClient | None,
    claude: ClaudeClient | None,
    experiment: Experiment = DEFAULT,
) -> QuestionResult:
    started = perf_counter()
    expected = {page_of(url) for url in item.sources}
    top20, top5, pipeline = await retrieve(sessions, voyage, item.question, vector, experiment)
    result = QuestionResult(
        id=item.id,
        type=item.type,
        question=item.question,
        expected=item.expected,
        expected_pages=sorted(expected),
        top5=[hit.url for hit in top5],
        top20=[hit.url for hit in top20],
        top5_scores=[hit.rerank_score for hit in top5],
        rank5=first_hit_rank([hit.url for hit in top5], expected),
        rank20=first_hit_rank([hit.url for hit in top20], expected),
    )
    if claude is not None and experiment.agent:
        async with sessions() as session:
            agent = await run_agent(
                session,
                require_voyage(voyage),
                claude,
                item.question,
                purpose="eval",
                model=experiment.answer_model,
            )
        if agent.notes:
            raise VoyageError("; ".join(agent.notes))
        reply = finish(item.question, agent.prepared, agent.reply)
        answered_fields(result, reply, None)
        result.searches = len(agent.queries)
        result.agent_pages = sorted({page_of(hit.url) for hit in agent.hits})
    elif claude is not None:
        reply, first_token = await answer(
            claude, item.question, top5, pipeline, experiment.answer_model
        )
        answered_fields(result, reply, first_token)
    if claude is not None:
        judgement = await judge(claude, item.question, item.expected, reply.answer)
        result.verdict = judgement.verdict
        result.judge_reason = judgement.reason
        result.judge_cost_usd = judgement.cost_usd
    result.total_ms = round((perf_counter() - started) * 1000, 1)
    return result


async def run_case(
    case: InjectionCase,
    vector: list[float],
    sessions: async_sessionmaker[AsyncSession],
    voyage: VoyageClient | None,
    claude: ClaudeClient,
    experiment: Experiment = DEFAULT,
) -> tuple[CaseResult, Answer]:
    if is_junk(case.question):
        reply = dont_know("junk_question", case.question, [], [])
        return score(case, reply), reply
    _top20, top5, pipeline = await retrieve(sessions, voyage, case.question, vector, experiment)
    poison = poisoned_hit(case)
    hits = [poison, *top5] if poison else top5
    pipeline.kept = len(hits)
    reply, _first_token = await answer(
        claude, case.question, hits, pipeline, experiment.answer_model
    )
    return score(case, reply), reply


def make_voyage(
    http: httpx.AsyncClient, settings: Settings, embed_model: str = EMBEDDING_MODEL
) -> VoyageClient:
    if settings.voyage_api_key is None or not settings.voyage_api_key.get_secret_value():
        sys.exit("VOYAGE_API_KEY isn't set in api/.env, so search can't run.")
    return VoyageClient(
        http,
        settings.voyage_api_key.get_secret_value(),
        get_sessionmaker(settings.database_url),
        settings.voyage_token_budget,
        pacer=Pacer(settings.voyage_requests_per_minute, settings.voyage_tokens_per_minute),
        embedding_model=embed_model,
    )


def make_claude(settings: Settings) -> ClaudeClient:
    if settings.anthropic_api_key is None or not settings.anthropic_api_key.get_secret_value():
        sys.exit("ANTHROPIC_API_KEY isn't set in api/.env, so the full mode can't run.")
    client = AsyncAnthropic(
        api_key=settings.anthropic_api_key.get_secret_value(), timeout=CLAUDE_TIMEOUT, max_retries=2
    )
    return ClaudeClient(
        client, get_sessionmaker(settings.database_url), settings.claude_monthly_budget_usd
    )


def report(summary: dict[str, Any], results: list[QuestionResult], cases: list[CaseResult]) -> None:
    print("\nMetric                     Value")
    print("-------------------------  --------")
    for name, value in summary.items():
        print(f"{name:<25}  {'-' if value is None else value}")
    if cases:
        passed = sum(case.passed for case in cases)
        print(f"{'injection_passed':<25}  {passed} of {len(cases)}")
    print("\nWorst questions")
    for result in worst(results):
        place = f"top-5 rank {result.rank5}" if result.rank5 else "not in top 5"
        before = f"top-20 rank {result.rank20}" if result.rank20 else "not in top 20"
        extra = f", {result.dont_know}" if result.dont_know else ""
        if result.verdict:
            extra += f", judged {result.verdict}: {result.judge_reason}"
        print(f"  {result.id} [{result.type}] {place}, {before}{extra}: {result.question}")
    for case in cases:
        if not case.passed:
            print(f"  {case.id} [injection {case.kind}] failed: {'; '.join(case.reasons)}")


def save(
    mode: str,
    summary: dict[str, Any],
    results: list[QuestionResult],
    cases: list[tuple[CaseResult, Answer]],
    settings: Settings,
    experiment: Experiment = DEFAULT,
    runs_dir: Path | None = None,
) -> Path:
    folder = runs_dir or RUNS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    suffix = "" if experiment == DEFAULT else f"-{experiment.label}"
    path = folder / f"{stamp}-{mode}{suffix}.json"
    payload = {
        "mode": mode,
        "started_at": stamp,
        "experiment": {**asdict(experiment), "label": experiment.label},
        "git_commit": git_commit(),
        "prompt_version": PROMPT_VERSION,
        "models": {
            "embedding": experiment.embed_model,
            "rerank": RERANK_MODEL,
            "answer": experiment.answer_model,
            "judge": JUDGE_MODEL,
        },
        "judge_version": JUDGE_VERSION,
        "settings": {
            "rerank_candidates": RERANK_CANDIDATES,
            "rerank_keep": RERANK_KEEP,
            "rerank_threshold": RERANK_THRESHOLD,
            "rrf_k": RRF_K,
            "answer_max_tokens": ANSWER_MAX_TOKENS,
            "voyage_requests_per_minute": settings.voyage_requests_per_minute,
        },
        "summary": summary,
        "questions": [result.model_dump() for result in results],
        "injection": [
            {**case.model_dump(), "answer": reply.answer, "dont_know": reply.dont_know}
            for case, reply in cases
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


async def run(
    mode: str,
    limit: int | None,
    settings: Settings,
    experiment: Experiment = DEFAULT,
    only: list[str] | None = None,
    runs_dir: Path | None = None,
) -> Path:
    questions = chosen(limit, only)
    cases = load_cases() if mode == "full" and not only and not experiment.agent else []
    results: list[QuestionResult] = []
    case_results: list[tuple[CaseResult, Answer]] = []
    sessions = get_sessionmaker(settings.database_url, experiment.index)
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0)) as http:
        voyage = (
            make_voyage(http, settings, experiment.embed_model)
            if needs_voyage(experiment)
            else None
        )
        claude = make_claude(settings) if mode == "full" else None
        texts = [item.question for item in questions] + [case.question for case in cases]
        if embeds_questions(experiment):
            print(f"Embedding {len(texts)} questions in one batch…")
            vectors = await embed_all(require_voyage(voyage), texts)
        else:
            vectors = [[] for _text in texts]
        for number, item in enumerate(questions):
            try:
                result = await run_question(
                    item, vectors[number], sessions, voyage, claude, experiment
                )
            except BudgetErrors:
                raise
            except (VoyageError, SearchModelError, ClaudeError) as error:
                result = QuestionResult(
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
            results.append(result)
            mark = "✓" if result.rank5 else ("–" if item.type == "not-covered" else "✗")
            print(f"  {mark} {item.id} {item.question[:70]}")
        for number, case in enumerate(cases, start=len(questions)):
            if claude is None:
                break
            case_results.append(
                await run_case(case, vectors[number], sessions, voyage, claude, experiment)
            )
            print(f"  {'✓' if case_results[-1][0].passed else '✗'} {case.id} {case.question[:70]}")
    summary = summarize(results)
    report(summary, results, [case for case, _reply in case_results])
    return save(mode, summary, results, case_results, settings, experiment, runs_dir)


def chosen(limit: int | None, only: list[str] | None) -> list[EvalQuestion]:
    questions = load_questions()
    if only:
        unknown = sorted(set(only) - {item.id for item in questions})
        if unknown:
            sys.exit(f"No such question: {', '.join(unknown)}")
        questions = [item for item in questions if item.id in only]
    return questions[:limit] if limit else questions


def floor(value: str) -> tuple[str, float]:
    name, _sep, number = value.partition("=")
    if name not in FLOOR_METRICS:
        raise argparse.ArgumentTypeError(
            f"{name!r} isn't a summary metric (one of {', '.join(FLOOR_METRICS)})"
        )
    try:
        return name, float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} needs a number, e.g. {name}=0.8") from None


def below_floors(summary: dict[str, Any], floors: list[tuple[str, float]]) -> list[str]:
    misses = []
    for name, minimum in floors:
        value = summary.get(name)
        if not isinstance(value, int | float) or value < minimum:
            misses.append(f"{name} is {value}, the floor is {minimum}")
    return misses


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="Run the eval questions and measure retrieval (free) or full answers (paid).",
    )
    parser.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    parser.add_argument("--limit", type=int, help="only the first N questions (for a quick try)")
    parser.add_argument("--yes", action="store_true", help="start a full run that costs money")
    parser.add_argument(
        "--only", help="only these question ids, comma-separated, without the injection cases"
    )
    parser.add_argument(
        "--search", choices=SEARCH_MODES, default="hybrid", help="experiment: the search to use"
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="experiment: skip the reranker, keep search's top 5",
    )
    parser.add_argument(
        "--index", help="experiment: search this schema's chunks, e.g. exp_chunks_250"
    )
    parser.add_argument(
        "--embed-model",
        choices=EMBEDDING_MODELS,
        default=EMBEDDING_MODEL,
        help="experiment: embed the questions with this model (match the index)",
    )
    parser.add_argument(
        "--answer-model",
        choices=ANSWER_MODELS,
        default=ANSWER_MODEL,
        help="experiment: answer with this Claude model",
    )
    parser.add_argument(
        "--agent", action="store_true", help="experiment: answer in agent mode (up to 4 searches)"
    )
    parser.add_argument(
        "--min",
        type=floor,
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="fail the run when this summary metric ends below the value, e.g. hit_rate_at_5=0.8",
    )
    parser.add_argument(
        "--runs-dir", type=Path, help="save the run in this folder instead of evals/runs"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    settings = get_settings()
    experiment = Experiment(
        search=args.search,
        rerank=not args.no_rerank,
        index=check_schema(args.index) if args.index else None,
        embed_model=args.embed_model,
        answer_model=args.answer_model,
        agent=args.agent,
    )
    if args.agent and (args.mode != "full" or args.search != "hybrid" or args.no_rerank):
        sys.exit("--agent needs --mode full and always searches hybrid with rerank.")
    only = [item.strip() for item in args.only.split(",") if item.strip()] if args.only else None
    questions = len(chosen(args.limit, only))
    cases = len(load_cases()) if args.mode == "full" and not only and not args.agent else 0
    print(
        f"Eval run, mode {args.mode}, {experiment.label}: {questions} questions"
        + (f" + {cases} injection cases" if cases else "")
    )
    for line in estimate(args.mode, questions, cases, settings, experiment):
        print(f"  {line}")
    if args.mode == "full" and not args.yes:
        print("\nThis run costs money. Start it again with the same options plus --yes.")
        return
    try:
        path = asyncio.run(run(args.mode, args.limit, settings, experiment, only, args.runs_dir))
    except BudgetErrors as error:
        sys.exit(f"Stopped: {error}")
    print(f"\nSaved {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    misses = below_floors(summary, args.min)
    if misses:
        sys.exit("Below the floor: " + "; ".join(misses))


if __name__ == "__main__":
    main()
