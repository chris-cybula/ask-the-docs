# Eval questions
# Loads evals/questions.jsonl: about 50 real questions about the Umbraco CMS 17 docs, each with an id, a type (how-to, api,
# concept, multi or not-covered), the expected answer in a sentence or two and the docs.umbraco.com pages that contain it.
# Not-covered questions have no sources: the right answer is "I don't know". The set was written from the docs, before any
# search tuning, and is frozen: questions are never changed to make a score look better. A malformed line stops loading
# with its line number.

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.jsonl"

DOCS_PREFIX = "https://docs.umbraco.com/umbraco-cms/17.latest/"

QuestionType = Literal["how-to", "api", "concept", "multi", "not-covered"]


class EvalQuestion(BaseModel):
    id: str = Field(pattern=r"^q\d{2,3}$")

    type: QuestionType

    question: str = Field(min_length=5)

    expected: str = Field(min_length=10)

    sources: list[str]

    @field_validator("sources")
    @classmethod
    def docs_links_only(cls, sources: list[str]) -> list[str]:
        wrong = [url for url in sources if not url.startswith(DOCS_PREFIX)]
        if wrong:
            raise ValueError(f"sources must be Umbraco CMS 17 docs links: {wrong}")
        return sources

    @property
    def answerable(self) -> bool:
        return self.type != "not-covered"

    @property
    def pages(self) -> set[str]:
        return {url.partition("#")[0] for url in self.sources}


class QuestionFileError(ValueError):
    pass


def load_questions(path: Path = QUESTIONS_FILE) -> list[EvalQuestion]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            questions.append(EvalQuestion.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as error:
            raise QuestionFileError(f"{path.name} line {number}: {error}") from error
    return questions
