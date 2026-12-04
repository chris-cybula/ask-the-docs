# Tests: Langfuse tracing
# With a fake Langfuse client: /ask makes one trace with the keyword, vector, hybrid, rerank and answer steps (the answer a
# generation with model, tokens and cost), and the prompt version and docs commit on the trace; the stream's generation
# records when the first text arrived; no keys means no tracer; over the monthly cap or after a Langfuse error the question
# is answered without a trace; the real client masks keys and sends only the app's own spans; and no API key reaches a
# trace, with anything shaped like a key masked.

import json
from collections.abc import Iterator
from typing import Any, cast

import pytest
from httpx import AsyncClient
from langfuse import Langfuse, is_langfuse_span
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.answer.prompt import ANSWER_MODEL, PROMPT_VERSION
from app.config import Settings
from app.main import TRACE_METADATA, app, get_langfuse, get_tracer
from app.tracing.budget import TraceBudget
from app.tracing.tracer import NO_TRACER, Tracer, mask_keys
from ingest.source import UMBRACO_CMS_17
from tests.fake_claude import FakeClaude, swap_claude

pytestmark = pytest.mark.anyio

QUESTION = {"question": "How do I create a Block List?"}


class FakeObservation:
    def __init__(self, **fields: Any) -> None:
        self.fields = dict(fields)
        self.children: list[FakeObservation] = []
        self.ended = False

    def start_observation(self, **fields: Any) -> "FakeObservation":
        child = FakeObservation(**fields)
        self.children.append(child)
        return child

    def update(self, **fields: Any) -> "FakeObservation":
        self.fields.update(fields)
        return self

    def end(self) -> "FakeObservation":
        self.ended = True
        return self

    def everything(self) -> str:
        parts = [json.dumps(self.fields, default=str)]
        parts += [child.everything() for child in self.children]
        return "\n".join(parts)


class FakeLangfuse:
    def __init__(self, broken: bool = False) -> None:
        self.broken = broken
        self.roots: list[FakeObservation] = []

    def start_observation(self, **fields: Any) -> FakeObservation:
        if self.broken:
            raise RuntimeError("Langfuse is down")
        root = FakeObservation(**fields)
        self.roots.append(root)
        return root


@pytest.fixture
def traced(database: async_sessionmaker[AsyncSession]) -> Iterator[FakeLangfuse]:
    fake = FakeLangfuse()
    use_tracer(fake, database)
    yield fake
    app.dependency_overrides.pop(get_tracer, None)


def use_tracer(
    fake: FakeLangfuse, database: async_sessionmaker[AsyncSession], units: int = 100
) -> None:
    async def tracer() -> Tracer:
        return Tracer(cast(Langfuse, fake), TraceBudget(database, units, 1.0), TRACE_METADATA)

    app.dependency_overrides[get_tracer] = tracer


async def test_ask_makes_one_trace_with_each_step(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
    traced: FakeLangfuse,
) -> None:
    response = await client.post("/ask", json=QUESTION)

    assert response.status_code == 200
    [root] = traced.roots
    assert root.fields["name"] == "ask"
    assert root.fields["input"] == QUESTION
    assert root.fields["metadata"]["prompt_version"] == PROMPT_VERSION
    assert root.fields["metadata"]["docs_commit"] == UMBRACO_CMS_17.commit
    assert root.fields["output"]["answer"] == response.json()["answer"]
    assert [child.fields["name"] for child in root.children] == [
        "keyword",
        "vector",
        "hybrid",
        "rerank",
        "answer",
    ]
    vector = root.children[1]
    assert vector.fields["level"] == "ERROR"
    answer = root.children[-1]
    assert answer.fields["as_type"] == "generation"
    assert answer.fields["model"] == ANSWER_MODEL
    assert answer.fields["usage_details"]["input"] == 1000
    assert answer.fields["usage_details"]["output"] == 200
    assert answer.fields["cost_details"]["total"] == pytest.approx(0.0002)
    assert root.ended
    assert all(child.ended for child in root.children)


async def test_the_streams_generation_records_the_first_token(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
    traced: FakeLangfuse,
) -> None:
    response = await client.post("/ask/stream", json=QUESTION)

    assert response.status_code == 200
    [root] = traced.roots
    assert root.fields["name"] == "ask-stream"
    answer = root.children[-1]
    assert answer.fields["name"] == "answer"
    assert "completion_start_time" in answer.fields
    assert answer.fields["usage_details"]["output"] == 200
    assert root.ended


async def test_no_keys_means_no_tracer() -> None:
    settings = Settings(_env_file=None, langfuse_public_key=None, langfuse_secret_key=None)

    assert await get_tracer(settings) is NO_TRACER


async def test_keys_make_a_tracer_that_sends_only_its_own_masked_spans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[dict[str, Any]] = []

    def fake_langfuse(**options: Any) -> dict[str, Any]:
        made.append(options)
        return options

    monkeypatch.setattr("app.main.Langfuse", fake_langfuse)
    get_langfuse.cache_clear()
    settings = Settings(
        _env_file=None,
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key=SecretStr("sk-lf-test"),
        langfuse_monthly_units=1234,
        langfuse_sample_rate=0.25,
        langfuse_period_start_day=16,
    )

    tracer = await get_tracer(settings)

    get_langfuse.cache_clear()
    [options] = made
    assert options["mask"] is mask_keys
    assert options["should_export_span"] is is_langfuse_span
    assert options["base_url"] == "https://cloud.langfuse.com"
    assert tracer.budget is not None
    assert (tracer.budget.monthly_units, tracer.budget.sample_rate) == (1234, 0.25)
    assert tracer.budget.period_start_day == 16


async def test_over_the_cap_the_question_is_answered_without_a_trace(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    fake = FakeLangfuse()
    use_tracer(fake, database, units=0)

    response = await client.post("/ask", json=QUESTION)

    assert response.status_code == 200
    assert response.json()["dont_know"] is None
    assert fake.roots == []


async def test_a_langfuse_error_never_breaks_an_answer(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    use_claude: FakeClaude,
) -> None:
    use_tracer(FakeLangfuse(broken=True), database)

    response = await client.post("/ask", json=QUESTION)

    assert response.status_code == 200
    assert response.json()["answer"].startswith("Create a Block List")


async def test_no_api_keys_reach_a_trace(
    client: AsyncClient,
    chunks: async_sessionmaker[AsyncSession],
    database: async_sessionmaker[AsyncSession],
    traced: FakeLangfuse,
) -> None:
    swap_claude(FakeClaude(text="Create a Block List [1]."), database)

    await client.post("/ask", json=QUESTION)

    everything = traced.roots[0].everything()
    assert "sk-ant-test-key" not in everything
    assert "pa-test-key" not in everything
    assert "bearer" not in everything.lower()
    assert "x-api-key" not in everything.lower()


def test_anything_shaped_like_a_key_is_masked() -> None:
    claude_prefix = "sk-ant-"
    data = {
        "question": f"My key is {claude_prefix}api03-abcdefgh12345 and pa-ABCDEFGH123456",
        "nested": ["sk-lf-1234567890ab", {"deep": "pk-lf-1234567890ab"}],
        "count": 3,
    }

    masked = mask_keys(data=data)

    assert masked == {
        "question": "My key is [redacted] and [redacted]",
        "nested": ["[redacted]", {"deep": "[redacted]"}],
        "count": 3,
    }
    assert mask_keys(data="Block List [1] in pa-ges") == "Block List [1] in pa-ges"
