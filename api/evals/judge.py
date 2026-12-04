# Eval judge
# Claude Sonnet 5.5, a stronger model than the Claude Haiku 5.5 that writes the answers, compares each app answer with the
# eval set's expected answer and returns correct, partly or wrong with a one-line reason. The rubric is short and has an
# example for each verdict. The reply is structured output (a JSON schema the API enforces) with the reason first and the
# verdict second, so the judge explains before it decides. For questions the docs don't cover, "correct" means the app
# declined ("I don't know" or the off-topic sentence) and any real answer is wrong. Citation markers like [1] are ignored.
# The rubric is a cached system prompt with its own version (JUDGE_VERSION, saved with every call) so runs can be compared.
# A refusal, a reply that doesn't parse or a Claude error gives the verdict "error" instead of stopping the run.

import json
import re
from typing import Literal

from anthropic.types import JSONOutputFormatParam, TextBlockParam
from pydantic import BaseModel, ValidationError

from app.claude import ClaudeBudgetError, ClaudeClient, ClaudeError

JUDGE_MODEL = "claude-sonnet-5-5"

JUDGE_VERSION = "judge-v1"

JUDGE_MAX_TOKENS = 2000

Verdict = Literal["correct", "partly", "wrong"]

RUBRIC = """You grade answers from a documentation assistant for Umbraco CMS 17. For each item you get the question, the
expected answer written by a person from the docs, and the assistant's answer. Decide how well the assistant's answer
matches the expected answer in substance. Wording, order, length and extra correct detail don't matter. Ignore citation
markers such as [1] or [2].

Verdicts:
- correct: it gives every key fact of the expected answer (the right steps, setting names, method names, values) and
  says nothing that contradicts it.
- partly: it gets the main point but misses a key fact from the expected answer, or adds a claim that is wrong but minor.
- wrong: it misses the main point, contradicts the expected answer, gives a wrong setting, name or value that matters,
  or declines a question the expected answer does answer.

When the expected answer starts with "I don't know", the docs don't cover the question: the assistant is correct only if
it declines (for example "I couldn't find this in the Umbraco docs." or "I can only answer questions about Umbraco CMS
17."), and wrong if it gives any real answer.

Examples:
1. Expected: "Set Umbraco:CMS:ModelsBuilder:ModelsMode to InMemoryAuto, SourceCodeAuto or SourceCodeManual."
   Answer: "Use the ModelsMode key under Umbraco:CMS:ModelsBuilder in appsettings.json; valid values are InMemoryAuto,
   SourceCodeAuto and SourceCodeManual [1]." -> correct (same key and the same three values).
2. Expected: "GET /umbraco/api/health/live returns 200 if the process responds; /ready returns 200 when running and 503
   when not ready." Answer: "Use /umbraco/api/health/ready, which returns 200 when the site is ready [1]." -> partly
   (right endpoint, but the 503 case and the live endpoint are missing).
3. Expected: "The connection string is named umbracoDbDSN." Answer: "Add a connection string called UmbracoDatabase
   [1]." -> wrong (the name matters and is wrong).
4. Expected: "I don't know: the docs don't cover AWS Lambda." Answer: "I couldn't find this in the Umbraco docs." ->
   correct.

Reply with JSON only: first "reason", one sentence naming what matched or what was missing or wrong, then "verdict"."""

SCHEMA: JSONOutputFormatParam = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "verdict": {"type": "string", "enum": ["correct", "partly", "wrong"]},
        },
        "required": ["reason", "verdict"],
        "additionalProperties": False,
    },
}

TAGS = re.compile(r"<(/?)(question|expected_answer|app_answer)\b", re.IGNORECASE)


class Judgement(BaseModel):
    verdict: Verdict | Literal["error"]

    reason: str

    cost_usd: float = 0.0


class JudgeReply(BaseModel):
    reason: str

    verdict: Verdict


def escape_tags(text: str) -> str:
    return TAGS.sub(lambda match: f"&lt;{match.group(1)}{match.group(2)}", text)


def judge_message(question: str, expected: str, answer: str) -> str:
    return (
        f"<question>\n{escape_tags(question)}\n</question>\n\n"
        f"<expected_answer>\n{escape_tags(expected)}\n</expected_answer>\n\n"
        f"<app_answer>\n{escape_tags(answer)}\n</app_answer>"
    )


def rubric_blocks() -> list[TextBlockParam]:
    return [{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral"}}]


def parse(text: str) -> JudgeReply | None:
    try:
        return JudgeReply.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError):
        return None


async def judge(claude: ClaudeClient, question: str, expected: str, answer: str) -> Judgement:
    try:
        reply = await claude.create(
            purpose="judge",
            model=JUDGE_MODEL,
            prompt_version=JUDGE_VERSION,
            system=rubric_blocks(),
            messages=[{"role": "user", "content": judge_message(question, expected, answer)}],
            max_tokens=JUDGE_MAX_TOKENS,
            effort="low",
            output_format=SCHEMA,
        )
    except ClaudeBudgetError:
        raise
    except ClaudeError as error:
        return Judgement(verdict="error", reason=f"the judge call failed: {error}")
    cost = float(reply.cost_usd)
    if reply.stop_reason == "refusal":
        return Judgement(verdict="error", reason="the judge declined to grade this", cost_usd=cost)
    parsed = parse(reply.text)
    if parsed is None:
        return Judgement(
            verdict="error", reason="the judge's reply wasn't valid JSON", cost_usd=cost
        )
    return Judgement(verdict=parsed.verdict, reason=parsed.reason, cost_usd=cost)
