# Answer pipeline
# answer_question() refuses junk questions before searching, runs the full search (hybrid top 20, reranked, best 5 above the
# score threshold), then asks Claude Haiku 5.5 to answer from those chunks only, with the versioned prompt. It returns the
# answer, the sources that were sent (each marked when the answer cites it as [n]), the model and prompt version, the token
# counts and cost, and notes for anything the reader should know: a search fallback, a refusal, an answer cut off at the
# length limit, or citations to sources that weren't sent (removed from the text). Each source's url links to its section.
# "I don't know" comes from four checks (see dont_know.py): a junk question, no chunk above the threshold (Claude isn't
# called), Claude's fixed not-covered sentence, or an answer with no valid citation left. It comes with the reason and
# links to the closest docs pages. Claude's fixed off-topic sentence becomes a short refusal with no links.
# The work is split so streaming shares it: prepare() runs everything before Claude (it can already end in "I don't know"),
# answer_request() builds the Claude call, and finish() runs every check on Claude's full reply.
# Every answer is saved in the answers table (its id comes back with it, for feedback) with a pipeline summary: chunks
# found, chunks kept and how long search, rerank and the answer took, and each source carries a short snippet.
# With a tracer, each question is one Langfuse trace: the search steps, then the Claude call as a generation with its
# messages, model, token counts and cost, and the final answer, its "I don't know" reason and the cited chunks.

from dataclasses import dataclass
from time import perf_counter
from typing import TypedDict

from anthropic.types import MessageParam, TextBlockParam
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.answer.citations import check_citations
from app.answer.dont_know import (
    ClosestPage,
    DontKnowReason,
    closest_pages,
    is_junk,
    log_dont_know,
    refusal_message,
    said_not_covered,
    said_off_topic,
)
from app.answer.prompt import (
    ANSWER_MAX_TOKENS,
    ANSWER_MODEL,
    PROMPT_VERSION,
    system_blocks,
    user_message,
)
from app.answer.store import save_answer
from app.claude import ClaudeBudgetError, ClaudeClient, ClaudeError, ClaudeReply
from app.search.hybrid import SearchHit
from app.search.rerank import RERANK_THRESHOLD, milliseconds, search
from app.tracing.tracer import NO_TRACE, NO_TRACER, Step, Trace, Tracer
from app.voyage import VoyageClient

REFUSED = "Claude declined to answer this question."

CUT_OFF = "The answer was cut off at the length limit."


def removed_note(numbers: list[int]) -> str:
    listed = "".join(f"[{number}]" for number in numbers)
    return f"Removed citations to sources that weren't sent: {listed}."


SNIPPET_CHARS = 220


class AnswerSource(BaseModel):
    number: int

    id: str

    url: str

    trail: list[str]

    snippet: str

    rerank_score: float | None

    cited: bool


class Pipeline(BaseModel):
    found: int

    kept: int

    threshold: float

    search_ms: float

    rerank_ms: float

    answer_ms: float | None = None


class AnswerUsage(BaseModel):
    input_tokens: int

    output_tokens: int

    cache_write_tokens: int

    cache_read_tokens: int

    cost_usd: float


class Answer(BaseModel):
    answer: str

    model: str | None

    prompt_version: str

    sources: list[AnswerSource]

    notes: list[str]

    dont_know: DontKnowReason | None = None

    closest: list[ClosestPage] = []

    usage: AnswerUsage | None

    pipeline: Pipeline | None = None

    id: int | None = None


def snippet(hit: SearchHit) -> str:
    header = " › ".join(hit.trail)
    body = hit.text.removeprefix(header).strip() if hit.text.startswith(header) else hit.text
    words = " ".join(body.split())
    if len(words) <= SNIPPET_CHARS:
        return words
    return words[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"


def answer_sources(hits: list[SearchHit], cited: list[int]) -> list[AnswerSource]:
    return [
        AnswerSource(
            number=number,
            id=hit.id,
            url=hit.url,
            trail=hit.trail,
            snippet=snippet(hit),
            rerank_score=hit.rerank_score,
            cited=number in cited,
        )
        for number, hit in enumerate(hits, start=1)
    ]


def usage_of(reply: ClaudeReply) -> AnswerUsage:
    return AnswerUsage(
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
        cache_write_tokens=reply.cache_write_tokens,
        cache_read_tokens=reply.cache_read_tokens,
        cost_usd=float(reply.cost_usd),
    )


def dont_know(
    reason: DontKnowReason,
    question: str,
    nearby: list[SearchHit],
    notes: list[str],
    reply: ClaudeReply | None = None,
    sent: list[SearchHit] | None = None,
    pipeline: Pipeline | None = None,
) -> Answer:
    log_dont_know(reason, question)
    closest = [] if reason == "off_topic" else closest_pages(nearby)
    return Answer(
        pipeline=pipeline,
        answer=refusal_message(reason, closest),
        model=reply.model if reply else None,
        prompt_version=reply.prompt_version if reply else PROMPT_VERSION,
        sources=answer_sources(sent or [], []),
        notes=notes,
        dont_know=reason,
        closest=closest,
        usage=usage_of(reply) if reply else None,
    )


def refusal_reason(answer: str) -> DontKnowReason:
    if said_off_topic(answer):
        return "off_topic"
    if said_not_covered(answer):
        return "model_said_not_covered"
    return "no_citation"


class AnswerRequest(TypedDict):
    purpose: str

    model: str

    prompt_version: str

    system: list[TextBlockParam]

    messages: list[MessageParam]

    max_tokens: int


def answer_request(question: str, hits: list[SearchHit]) -> AnswerRequest:
    return {
        "purpose": "answer",
        "model": ANSWER_MODEL,
        "prompt_version": PROMPT_VERSION,
        "system": system_blocks(),
        "messages": [{"role": "user", "content": user_message(question, hits)}],
        "max_tokens": ANSWER_MAX_TOKENS,
    }


@dataclass
class Prepared:
    hits: list[SearchHit]

    notes: list[str]

    pipeline: Pipeline


async def prepare(
    session: AsyncSession, voyage: VoyageClient | None, question: str, trace: Trace = NO_TRACE
) -> Answer | Prepared:
    if is_junk(question):
        return dont_know("junk_question", question, [], [])
    found = await search(session, voyage, question, trace=trace)
    notes = [found.fallback] if found.fallback else []
    pipeline = Pipeline(
        found=found.found,
        kept=len(found.hits),
        threshold=RERANK_THRESHOLD,
        search_ms=found.timings.get("search", 0.0),
        rerank_ms=found.timings.get("rerank", 0.0),
    )
    if not found.hits:
        return dont_know("below_threshold", question, found.closest, notes, pipeline=pipeline)
    return Prepared(hits=found.hits, notes=notes, pipeline=pipeline)


def finish(question: str, prepared: Prepared, reply: ClaudeReply) -> Answer:
    hits = prepared.hits
    notes = list(prepared.notes)
    if reply.stop_reason == "refusal":
        notes.append(REFUSED)
        return Answer(
            answer=REFUSED,
            model=reply.model,
            prompt_version=reply.prompt_version,
            sources=answer_sources(hits, []),
            notes=notes,
            usage=usage_of(reply),
            pipeline=prepared.pipeline,
        )
    if not reply.text:
        raise ClaudeError("Claude sent an empty answer.")
    if reply.stop_reason == "max_tokens":
        notes.append(CUT_OFF)
    citations = check_citations(reply.text, len(hits))
    if not citations.used:
        return dont_know(
            refusal_reason(reply.text), question, hits, notes, reply, hits, prepared.pipeline
        )
    if citations.removed:
        notes.append(removed_note(citations.removed))
    return Answer(
        answer=citations.text,
        model=reply.model,
        prompt_version=reply.prompt_version,
        sources=answer_sources(hits, citations.used),
        notes=notes,
        usage=usage_of(reply),
        pipeline=prepared.pipeline,
    )


def error_detail(error: ClaudeError) -> str:
    if isinstance(error, ClaudeBudgetError):
        return str(error)
    return f"The answer is unavailable because Claude didn't answer. Try again soon. ({error})"


def generation_input(request: AnswerRequest) -> dict[str, object]:
    return {
        "prompt_version": request["prompt_version"],
        "max_tokens": request["max_tokens"],
        "messages": request["messages"],
    }


def record_reply(step: Step, reply: ClaudeReply) -> None:
    step.update(
        output=reply.text,
        usage_details={
            "input": reply.input_tokens,
            "output": reply.output_tokens,
            "cache_read_input_tokens": reply.cache_read_tokens,
            "cache_creation_input_tokens": reply.cache_write_tokens,
        },
        cost_details={"total": float(reply.cost_usd)},
        metadata={"stop_reason": reply.stop_reason, "claude_call_id": reply.call_id},
    )


def summary(answer: Answer) -> dict[str, object]:
    return {
        "answer": answer.answer,
        "dont_know": answer.dont_know,
        "cited": [source.id for source in answer.sources if source.cited],
        "notes": answer.notes,
        "answer_id": answer.id,
    }


def with_answer_time(answer: Answer, started: float) -> Answer:
    if answer.pipeline is not None:
        answer.pipeline.answer_ms = milliseconds(perf_counter() - started)
    return answer


async def answer_question(
    session: AsyncSession,
    voyage: VoyageClient | None,
    claude: ClaudeClient,
    question: str,
    tracer: Tracer = NO_TRACER,
) -> Answer:
    started = perf_counter()
    async with tracer.question(question, "ask") as trace:
        prepared = await prepare(session, voyage, question, trace)
        if isinstance(prepared, Answer):
            answer = prepared
        else:
            request = answer_request(question, prepared.hits)
            asked = perf_counter()
            with trace.step(
                "answer",
                as_type="generation",
                model=request["model"],
                input=generation_input(request),
            ) as step:
                reply = await claude.create(**request)
                record_reply(step, reply)
            answer = with_answer_time(finish(question, prepared, reply), asked)
        answer.id = await save_answer(session, question, answer, "ask", started)
        trace.finish(output=summary(answer))
        return answer
