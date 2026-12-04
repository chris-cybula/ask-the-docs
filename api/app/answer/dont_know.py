# "I don't know"
# The four places an answer becomes "I don't know", cheapest first: before search (a junk question with fewer than 3 letters
# or only one letter repeated, so nothing is spent), after reranking (no chunk above the threshold, so Claude isn't called),
# in the prompt (Claude answers with the fixed not-covered sentence) and after the answer (no valid citation is left, so the
# answer isn't backed by any source and is replaced). Claude's fixed off-topic sentence is a refusal too, with no links,
# since the question isn't about Umbraco. Each refusal carries its reason, which is logged for the evals.
# The user sees a friendly message and, for a docs question, links to the closest docs pages, one link per page, each
# with its chunk id and rerank score so the screen can show how close it came to the cut-off.

import logging
from typing import Literal

from pydantic import BaseModel

from app.answer.prompt import NOT_COVERED, OFF_TOPIC
from app.search.hybrid import SearchHit

DontKnowReason = Literal[
    "junk_question", "below_threshold", "model_said_not_covered", "off_topic", "no_citation"
]

MIN_LETTERS = 3

CLOSEST_PAGES = 3

JUNK_MESSAGE = (
    "That doesn't look like a question I can search for. "
    "Ask about Umbraco CMS 17, for example: How do I create a Block List?"
)

DONT_KNOW_WITH_LINKS = f"{NOT_COVERED} These pages came closest, so they may still help."

DONT_KNOW_WITHOUT_LINKS = f"{NOT_COVERED} Try asking with different words."

QUOTES = "\"'“”‘’ "

logger = logging.getLogger(__name__)


class ClosestPage(BaseModel):
    id: str

    title: str

    url: str

    score: float | None = None


def is_junk(question: str) -> bool:
    letters = [character for character in question.casefold() if character.isalpha()]
    return len(letters) < MIN_LETTERS or len(set(letters)) < 2


def starts_with(answer: str, sentence: str) -> bool:
    return answer.strip(QUOTES).casefold().startswith(sentence.casefold().rstrip("."))


def said_not_covered(answer: str) -> bool:
    return starts_with(answer, NOT_COVERED)


def said_off_topic(answer: str) -> bool:
    return starts_with(answer, OFF_TOPIC)


def closest_pages(hits: list[SearchHit], limit: int = CLOSEST_PAGES) -> list[ClosestPage]:
    pages: dict[str, ClosestPage] = {}
    for hit in hits:
        page = hit.url.partition("#")[0]
        if page not in pages:
            pages[page] = ClosestPage(
                id=hit.id, title=" › ".join(hit.trail), url=hit.url, score=hit.rerank_score
            )
    return list(pages.values())[:limit]


def dont_know_message(closest: list[ClosestPage]) -> str:
    return DONT_KNOW_WITH_LINKS if closest else DONT_KNOW_WITHOUT_LINKS


def refusal_message(reason: DontKnowReason, closest: list[ClosestPage]) -> str:
    if reason == "junk_question":
        return JUNK_MESSAGE
    if reason == "off_topic":
        return OFF_TOPIC
    return dont_know_message(closest)


def log_dont_know(reason: DontKnowReason, question: str) -> None:
    logger.info("I don't know (%s): %s", reason, question[:120])
