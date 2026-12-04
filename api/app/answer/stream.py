# Streaming answers
# stream_answer() runs the same pipeline as /ask but sends it as Server-Sent Events, so the first words reach the browser in
# about a second: "sources" first (the chunks Claude will read, with the search and rerank counts and times), then one "delta" per piece of answer text
# as Claude writes it, then "done" with the final answer. Citations and the "I don't know" checks need the whole text, so
# they run at the end: "done" carries the cleaned answer (made-up citations removed, or "I don't know" in place of an
# uncited answer), which replaces the streamed draft, plus which sources were cited, the notes and the cost.
# Junk questions and questions with no chunk above the threshold skip Claude: "sources" (empty) then "done" straight away.
# A Claude error, a reached budget or an empty answer sends an "error" event instead of "done". If the reader leaves, the
# generator is cancelled, which closes the Claude stream so Claude stops writing tokens nobody reads.
# With a tracer, the stream is one Langfuse trace like /ask, and the generation records when the first text arrived, so
# Langfuse shows the time to first token.

from collections.abc import AsyncIterator
from contextlib import aclosing
from datetime import UTC, datetime
from time import perf_counter

from fastapi.sse import ServerSentEvent
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.answer.answer import (
    Answer,
    AnswerSource,
    Pipeline,
    answer_request,
    answer_sources,
    error_detail,
    finish,
    generation_input,
    prepare,
    record_reply,
    summary,
    with_answer_time,
)
from app.answer.store import save_answer
from app.claude import ClaudeClient, ClaudeError, ClaudeReply
from app.tracing.tracer import NO_TRACER, Tracer
from app.voyage import VoyageClient


class SourcesEvent(BaseModel):
    sources: list[AnswerSource]

    notes: list[str]

    pipeline: Pipeline | None = None


class DeltaEvent(BaseModel):
    text: str


class ErrorEvent(BaseModel):
    detail: str


class DoneEvent(Answer):
    question: str


def done(question: str, answer: Answer) -> ServerSentEvent:
    return ServerSentEvent(event="done", data=DoneEvent(question=question, **answer.model_dump()))


async def stream_answer(
    session: AsyncSession,
    voyage: VoyageClient | None,
    claude: ClaudeClient,
    question: str,
    tracer: Tracer = NO_TRACER,
) -> AsyncIterator[ServerSentEvent]:
    started = perf_counter()
    async with tracer.question(question, "ask-stream") as trace:
        prepared = await prepare(session, voyage, question, trace)
        if isinstance(prepared, Answer):
            prepared.id = await save_answer(session, question, prepared, "ask-stream", started)
            trace.finish(output=summary(prepared))
            yield ServerSentEvent(
                event="sources",
                data=SourcesEvent(sources=[], notes=prepared.notes, pipeline=prepared.pipeline),
            )
            yield done(question, prepared)
            return
        yield ServerSentEvent(
            event="sources",
            data=SourcesEvent(
                sources=answer_sources(prepared.hits, []),
                notes=prepared.notes,
                pipeline=prepared.pipeline,
            ),
        )
        request = answer_request(question, prepared.hits)
        asked = perf_counter()
        reply: ClaudeReply | None = None
        try:
            with trace.step(
                "answer",
                as_type="generation",
                model=request["model"],
                input=generation_input(request),
            ) as step:
                async with aclosing(claude.stream(**request)) as pieces:
                    async for item in pieces:
                        if isinstance(item, ClaudeReply):
                            reply = item
                            record_reply(step, reply)
                        else:
                            if step.first_output():
                                step.update(completion_start_time=datetime.now(UTC))
                            yield ServerSentEvent(event="delta", data=DeltaEvent(text=item))
            if reply is None:
                raise ClaudeError("Claude's stream ended without a final message.")
            answer = with_answer_time(finish(question, prepared, reply), asked)
            answer.id = await save_answer(session, question, answer, "ask-stream", started)
        except ClaudeError as error:
            trace.finish(output={"error": error_detail(error)})
            yield ServerSentEvent(event="error", data=ErrorEvent(detail=error_detail(error)))
            return
        trace.finish(output=summary(answer))
        yield done(question, answer)
