# Saved answers and feedback
# save_answer() keeps every answer the API gives (/ask, /ask/stream and /ask/agent, "I don't know" included): the question,
# the answer text, the chunks sent to Claude and the ones it cited, the model, prompt version, tokens, cost and total time,
# so feedback on a bad answer shows exactly what search found. save_feedback() keeps one thumbs up or down per answer with an optional
# comment; voting again replaces the earlier vote. It returns None when the answer doesn't exist.

from decimal import Decimal
from time import perf_counter
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.tables import Feedback, StoredAnswer

if TYPE_CHECKING:
    from app.answer.answer import Answer

Vote = Literal["up", "down"]


class SavedFeedback(BaseModel):
    answer_id: int

    vote: Vote

    comment: str | None


async def save_answer(
    session: AsyncSession, question: str, answer: "Answer", endpoint: str, started: float
) -> int:
    usage = answer.usage
    row = StoredAnswer(
        endpoint=endpoint,
        question=question,
        answer=answer.answer,
        dont_know=answer.dont_know,
        chunk_ids=[source.id for source in answer.sources],
        cited_ids=[source.id for source in answer.sources if source.cited],
        model=answer.model,
        prompt_version=answer.prompt_version,
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        cost_usd=Decimal(str(usage.cost_usd)) if usage else None,
        duration_ms=round((perf_counter() - started) * 1000, 1),
    )
    session.add(row)
    await session.commit()
    return row.id


async def save_feedback(
    session: AsyncSession, answer_id: int, vote: Vote, comment: str | None
) -> SavedFeedback | None:
    if await session.get(StoredAnswer, answer_id) is None:
        return None
    statement = (
        insert(Feedback)
        .values(answer_id=answer_id, vote=vote, comment=comment)
        .on_conflict_do_update(
            index_elements=[Feedback.answer_id],
            set_={"vote": vote, "comment": comment, "updated_at": func.now()},
        )
    )
    await session.execute(statement)
    await session.commit()
    return SavedFeedback(answer_id=answer_id, vote=vote, comment=comment)
