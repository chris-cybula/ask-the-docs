# Tests: the "I don't know" checks
# Junk questions (too few letters, one letter repeated, only digits or symbols) are spotted while real short questions pass;
# Claude's fixed not-covered and off-topic sentences are recognised with or without quotes and in any case; the closest
# pages keep one link per docs page, best first, and the message only promises links when there are some.

import pytest

from app.answer.dont_know import (
    DONT_KNOW_WITH_LINKS,
    DONT_KNOW_WITHOUT_LINKS,
    closest_pages,
    dont_know_message,
    is_junk,
    said_not_covered,
    said_off_topic,
)
from app.answer.prompt import NOT_COVERED, OFF_TOPIC
from app.search.hybrid import SearchHit


@pytest.mark.parametrize("question", ["", "   ", "???", "hi", "aaaaaa", "123 456", "!!! a !!!"])
def test_junk_questions_are_spotted(question: str) -> None:
    assert is_junk(question)


@pytest.mark.parametrize("question", ["How do I create a Block List?", "SMTP", "CMS 17 upgrade"])
def test_real_questions_pass(question: str) -> None:
    assert not is_junk(question)


@pytest.mark.parametrize(
    "answer", [NOT_COVERED, f'"{NOT_COVERED}"', NOT_COVERED.upper(), f"  {NOT_COVERED} Sorry."]
)
def test_the_fixed_phrase_is_recognised(answer: str) -> None:
    assert said_not_covered(answer)


def test_a_real_answer_is_not_the_fixed_phrase() -> None:
    assert not said_not_covered("Register the handler in Program.cs [1].")
    assert not said_off_topic("Register the handler in Program.cs [1].")


def test_the_off_topic_sentence_is_recognised() -> None:
    assert said_off_topic(f'"{OFF_TOPIC}"')
    assert not said_not_covered(OFF_TOPIC)


def hit(url: str, title: str) -> SearchHit:
    return SearchHit(id=url, url=url, trail=[title, "Section"], text=title, score=0.1)


def test_closest_pages_keep_one_link_per_page() -> None:
    hits = [
        hit("https://docs.example/a#one", "A"),
        hit("https://docs.example/a#two", "A again"),
        hit("https://docs.example/b", "B"),
        hit("https://docs.example/c#x", "C"),
        hit("https://docs.example/d", "D"),
    ]

    pages = closest_pages(hits)

    assert [page.url for page in pages] == [
        "https://docs.example/a#one",
        "https://docs.example/b",
        "https://docs.example/c#x",
    ]
    assert pages[0].title == "A › Section"
    assert pages[0].id == "https://docs.example/a#one"


def test_the_message_only_promises_links_when_there_are_some() -> None:
    assert dont_know_message(closest_pages([hit("https://docs.example/a", "A")])) == (
        DONT_KNOW_WITH_LINKS
    )
    assert dont_know_message([]) == DONT_KNOW_WITHOUT_LINKS
