# Agent mode
# answer_with_agent() answers hard questions, such as ones that need two docs pages, by letting Claude Haiku 5.5 search for
# itself. Claude gets the question and one tool, search_docs (a query in, the best chunks out: the app's full search, hybrid
# then reranked, best 5 above the 0.55 threshold), and can call it again with other words for each part of the question.
# Chunks are numbered across the whole conversation and a chunk already returned keeps its number, so citations [n] point
# at one list. The loop is capped at 4 searches: after the 4th, any further tool call is answered with "limit reached" and
# the next Claude call has tools switched off, so Claude must answer with what it has (at most 5 Claude calls a question).
# The final reply goes through the same checks as plain answers (finish() in answer.py): citations are checked against
# every chunk the searches returned, made-up ones are removed, and an answer with no valid citation or Claude's
# not-covered sentence becomes "I don't know". Cost, tokens and time are the totals over every Claude call and search, and
# a note lists the searches Claude ran. Each Claude call reserves its own worst case, so the monthly budget still holds.
# Doc text in tool results is escaped like the plain prompt's sources, but it could still steer Claude's next search query;
# that is bounded by the 4-search cap, and every query shows in the note.

from dataclasses import dataclass, field
from decimal import Decimal
from time import perf_counter
from typing import cast

from anthropic.types import (
    ContentBlockParam,
    MessageParam,
    TextBlockParam,
    ToolParam,
    ToolResultBlockParam,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.answer.answer import (
    Answer,
    Pipeline,
    Prepared,
    dont_know,
    finish,
    record_reply,
    summary,
)
from app.answer.dont_know import closest_pages, is_junk, refusal_message
from app.answer.prompt import (
    ANSWER_MODEL,
    NOT_COVERED,
    SYSTEM_PROMPT,
    escape_prompt_tags,
    format_source,
)
from app.answer.store import save_answer
from app.claude import ClaudeClient, ClaudeReply
from app.search.hybrid import SearchHit
from app.search.rerank import RERANK_THRESHOLD, search
from app.tracing.budget import AGENT_UNITS_PER_TRACE
from app.tracing.tracer import NO_TRACE, NO_TRACER, Trace, Tracer
from app.voyage import VoyageClient

AGENT_PROMPT_VERSION = "agent-v1"

MAX_SEARCHES = 4

AGENT_MAX_TOKENS = 1024

MAX_QUERY_CHARS = 200

SEARCH_TOOL_NAME = "search_docs"

SEARCH_TOOL: ToolParam = {
    "name": SEARCH_TOOL_NAME,
    "description": (
        "Search the Umbraco CMS 17 documentation. Returns the best matching excerpts as numbered <source> blocks, "
        "or says nothing scored high enough. Use short, specific queries in the docs' own words, one topic per "
        "query, and search again with other words when the results miss part of the question."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A short search query, e.g. 'register a notification handler in Program.cs'.",
            }
        },
        "required": ["query"],
    },
}

AGENT_RULES = f"""

Agent mode: this conversation works differently from the layout above.
- The user message holds only the <question>. You find the sources yourself with the {SEARCH_TOOL_NAME} tool.
- Each search returns numbered <source> blocks. The numbers run across the whole conversation and never repeat, so \
cite the numbers exactly as given, from any search.
- Search for each part of the question. If a search misses a part, search again with other words. You can search at \
most {MAX_SEARCHES} times, so don't repeat a query.
- When the sources cover the question, or the tool says the limit is reached, stop searching and write the final \
answer by the rules above. If no search found the answer, reply with exactly "{NOT_COVERED}\""""

LIMIT_REACHED = (
    f"Search limit reached ({MAX_SEARCHES} searches). Answer now from the sources you already have."
)

NOTHING_FOUND = (
    "No excerpt scored high enough for this query. Try other words, or answer with what you have."
)


@dataclass
class AgentRun:
    hits: list[SearchHit] = field(default_factory=list)

    queries: list[str] = field(default_factory=list)

    replies: list[ClaudeReply] = field(default_factory=list)

    closest: list[SearchHit] = field(default_factory=list)

    notes: list[str] = field(default_factory=list)

    found: int = 0

    search_ms: float = 0.0

    rerank_ms: float = 0.0

    limit_reached: bool = False

    @property
    def reply(self) -> ClaudeReply:
        last = self.replies[-1]
        return last.model_copy(
            update={
                "input_tokens": sum(reply.input_tokens for reply in self.replies),
                "output_tokens": sum(reply.output_tokens for reply in self.replies),
                "cache_write_tokens": sum(reply.cache_write_tokens for reply in self.replies),
                "cache_read_tokens": sum(reply.cache_read_tokens for reply in self.replies),
                "cost_usd": sum((reply.cost_usd for reply in self.replies), Decimal(0)),
            }
        )

    @property
    def prepared(self) -> Prepared:
        return Prepared(
            hits=self.hits,
            notes=[*self.notes, searches_note(self.queries, self.limit_reached)],
            pipeline=Pipeline(
                found=self.found,
                kept=len(self.hits),
                threshold=RERANK_THRESHOLD,
                search_ms=round(self.search_ms, 1),
                rerank_ms=round(self.rerank_ms, 1),
            ),
        )


def agent_system() -> list[TextBlockParam]:
    return [
        {
            "type": "text",
            "text": SYSTEM_PROMPT + AGENT_RULES,
            "cache_control": {"type": "ephemeral"},
        }
    ]


def question_message(question: str) -> str:
    return f"<question>\n{escape_prompt_tags(question)}\n</question>"


def searches_note(queries: list[str], limit_reached: bool) -> str:
    if not queries:
        return "Agent mode: Claude answered without searching."
    listed = "; ".join(f'"{query}"' for query in queries)
    count = f"{len(queries)} search{'es' if len(queries) != 1 else ''}"
    return f"Agent mode, {count}{' (the limit)' if limit_reached else ''}: {listed}."


def query_of(tool_input: dict[str, object], question: str) -> str:
    query = " ".join(str(tool_input.get("query", "")).split())[:MAX_QUERY_CHARS]
    return query or question


async def run_search(
    session: AsyncSession,
    voyage: VoyageClient | None,
    run: AgentRun,
    query: str,
    trace: Trace,
) -> str:
    run.queries.append(query)
    found = await search(session, voyage, query, trace=trace)
    run.found += found.found
    run.search_ms += found.timings.get("search", 0.0)
    run.rerank_ms += found.timings.get("rerank", 0.0)
    if found.fallback and found.fallback not in run.notes:
        run.notes.append(found.fallback)
    known = {hit.id for hit in run.closest}
    run.closest.extend(hit for hit in found.closest if hit.id not in known)
    if not found.hits:
        return NOTHING_FOUND
    numbers = {hit.id: number for number, hit in enumerate(run.hits, start=1)}
    blocks: list[str] = []
    for hit in found.hits:
        if hit.id not in numbers:
            run.hits.append(hit)
            numbers[hit.id] = len(run.hits)
        blocks.append(format_source(numbers[hit.id], hit))
    return "<sources>\n" + "\n".join(blocks) + "\n</sources>"


async def run_agent(
    session: AsyncSession,
    voyage: VoyageClient | None,
    claude: ClaudeClient,
    question: str,
    trace: Trace = NO_TRACE,
    purpose: str = "agent",
    model: str = ANSWER_MODEL,
) -> AgentRun:
    run = AgentRun()
    messages: list[MessageParam] = [{"role": "user", "content": question_message(question)}]
    while True:
        tools_off = len(run.queries) >= MAX_SEARCHES
        with trace.step(
            f"agent turn {len(run.replies) + 1}",
            as_type="generation",
            model=model,
            input={"prompt_version": AGENT_PROMPT_VERSION, "messages": messages},
        ) as step:
            reply = await claude.create(
                purpose=purpose,
                model=model,
                prompt_version=AGENT_PROMPT_VERSION,
                system=agent_system(),
                messages=messages,
                max_tokens=AGENT_MAX_TOKENS,
                tools=[SEARCH_TOOL],
                tool_choice={"type": "none"} if tools_off else {"type": "auto"},
            )
            record_reply(step, reply)
        run.replies.append(reply)
        if not reply.tool_calls or tools_off:
            return run
        results: list[ToolResultBlockParam] = []
        for call in reply.tool_calls:
            if len(run.queries) >= MAX_SEARCHES:
                run.limit_reached = True
                content = LIMIT_REACHED
            else:
                content = await run_search(
                    session, voyage, run, query_of(call.input, question), trace
                )
                if len(run.queries) >= MAX_SEARCHES:
                    run.limit_reached = True
                    content += "\n\n" + LIMIT_REACHED
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": content})
        messages.append(
            {"role": "assistant", "content": cast(list[ContentBlockParam], reply.content)}
        )
        messages.append({"role": "user", "content": results})


async def answer_with_agent(
    session: AsyncSession,
    voyage: VoyageClient | None,
    claude: ClaudeClient,
    question: str,
    tracer: Tracer = NO_TRACER,
) -> Answer:
    started = perf_counter()
    async with tracer.question(question, "ask-agent", AGENT_UNITS_PER_TRACE) as trace:
        if is_junk(question):
            answer = dont_know("junk_question", question, [], [])
        else:
            run = await run_agent(session, voyage, claude, question, trace)
            answer = finish(question, run.prepared, run.reply)
            if answer.dont_know not in (None, "off_topic") and not answer.closest and run.closest:
                answer.closest = closest_pages(run.closest)
                answer.answer = refusal_message(answer.dont_know, answer.closest)
            if answer.pipeline is not None:
                answer.pipeline.answer_ms = round(
                    (perf_counter() - started) * 1000 - run.search_ms - run.rerank_ms, 1
                )
        answer.id = await save_answer(session, question, answer, "ask-agent", started)
        trace.finish(output=summary(answer))
        return answer
