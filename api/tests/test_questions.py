# Tests: the eval question set
# The set has 50 questions with unique ids and wording, in the planned mix (20 how-to, 10 exact names, 10 concept, 5 that
# need two pages, 5 the docs don't cover); answerable questions link to Umbraco CMS 17 docs pages, two-page questions to
# at least two pages, and not-covered questions to none; and a malformed line stops loading with its line number.

from collections import Counter
from pathlib import Path

import pytest

from evals.questions import EvalQuestion, QuestionFileError, load_questions

QUESTIONS = load_questions()


def test_there_are_50_questions_with_unique_ids_and_wording() -> None:
    assert len(QUESTIONS) == 50
    assert len({question.id for question in QUESTIONS}) == 50
    assert len({question.question.casefold() for question in QUESTIONS}) == 50


def test_the_mix_matches_the_plan() -> None:
    assert Counter(question.type for question in QUESTIONS) == {
        "how-to": 20,
        "api": 10,
        "concept": 10,
        "multi": 5,
        "not-covered": 5,
    }


@pytest.mark.parametrize("question", QUESTIONS, ids=lambda question: question.id)
def test_sources_fit_the_question_type(question: EvalQuestion) -> None:
    if not question.answerable:
        assert question.sources == []
    elif question.type == "multi":
        assert len(question.pages) >= 2
    else:
        assert question.sources


def test_a_malformed_line_names_its_line(tmp_path: Path) -> None:
    file = tmp_path / "questions.jsonl"
    file.write_text(
        '{"id": "q01", "type": "how-to", "question": "How do I do it?", "expected": "Like this, really.", '
        '"sources": ["https://docs.umbraco.com/umbraco-cms/17.latest/a"]}\n'
        '{"id": "q02", "type": "how-to", "question": "Where is it set?", "expected": "Over there, really.", '
        '"sources": ["https://example.com/page"]}\n',
        encoding="utf-8",
    )

    with pytest.raises(QuestionFileError, match="line 2"):
        load_questions(file)
