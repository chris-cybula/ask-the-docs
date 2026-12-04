# Langfuse tracing
# One trace per question: a root "ask" span with the question, the prompt version, the docs commit and the answer model,
# and child steps for keyword search, vector search, hybrid merging, reranking and the Claude call (a generation with the
# model, token counts and cost). Steps are started on their parent explicitly, not through the current context, so they
# work inside the streaming generator too. A step that raises is marked as an error and the error goes on up.
# Tracing is off when the Langfuse keys are missing (tests and CI never have them), when the sample rate skips a question,
# or when the monthly unit cap is reached. It never blocks or breaks an answer: the SDK sends from a background thread, and
# any error from a Langfuse call is logged once and ignored.
# No keys reach a trace: steps only carry chosen fields, never request headers, settings or client objects, and a mask
# replaces anything shaped like an Anthropic, Voyage or Langfuse key with [redacted] before it leaves the app.

import logging
import re
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, TypeVar

from langfuse import Langfuse

from app.tracing.budget import UNITS_PER_TRACE, TraceBudget

KEY_SHAPES = re.compile(r"\b(?:sk-ant-|sk-lf-|pk-lf-|pa-)[A-Za-z0-9_\-]{8,}")

REDACTED = "[redacted]"

Result = TypeVar("Result")

logger = logging.getLogger(__name__)


def mask_keys(*, data: Any, **_kwargs: Any) -> Any:
    if isinstance(data, str):
        return KEY_SHAPES.sub(REDACTED, data)
    if isinstance(data, dict):
        return {key: mask_keys(data=value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return [mask_keys(data=value) for value in data]
    return data


class Quiet:
    def __init__(self) -> None:
        self.warned = False

    def run(self, action: Callable[[], Result]) -> Result | None:
        try:
            return action()
        except Exception as error:
            if not self.warned:
                self.warned = True
                logger.warning("Langfuse tracing failed, answers go on untraced: %s", error)
            return None


QUIET = Quiet()


class Step:
    def __init__(self, observation: Any | None) -> None:
        self.observation = observation
        self.has_output = False

    def first_output(self) -> bool:
        first = not self.has_output
        self.has_output = True
        return first

    def update(self, **fields: Any) -> None:
        observation = self.observation
        if observation is not None:
            QUIET.run(lambda: observation.update(**fields))

    def fail(self, error: BaseException) -> None:
        self.update(level="ERROR", status_message=f"{error.__class__.__name__}: {error}")

    def end(self) -> None:
        observation = self.observation
        if observation is not None:
            QUIET.run(observation.end)


class Trace:
    def __init__(self, root: Any | None = None) -> None:
        self.root = root

    @contextmanager
    def step(self, name: str, as_type: str = "span", **fields: Any) -> Iterator[Step]:
        root = self.root
        observation = (
            QUIET.run(lambda: root.start_observation(name=name, as_type=as_type, **fields))
            if root is not None
            else None
        )
        step = Step(observation)
        try:
            yield step
        except BaseException as error:
            step.fail(error)
            raise
        finally:
            step.end()

    def finish(self, **fields: Any) -> None:
        Step(self.root).update(**fields)


NO_TRACE = Trace()


class Tracer:
    def __init__(
        self,
        client: Langfuse | None = None,
        budget: TraceBudget | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        self.client = client
        self.budget = budget
        self.metadata = metadata or {}

    async def allowed(self, units: int) -> bool:
        return (
            self.client is not None and self.budget is not None and await self.budget.allow(units)
        )

    @asynccontextmanager
    async def question(
        self, question: str, endpoint: str, units: int = UNITS_PER_TRACE
    ) -> AsyncIterator[Trace]:
        client = self.client
        if client is None or not await self.allowed(units):
            yield NO_TRACE
            return
        root = QUIET.run(
            lambda: client.start_observation(
                name=endpoint,
                input={"question": question},
                metadata=self.metadata,
                version=self.metadata.get("prompt_version"),
            )
        )
        trace = Trace(root)
        try:
            yield trace
        except BaseException as error:
            Step(root).fail(error)
            raise
        finally:
            Step(root).end()


NO_TRACER = Tracer()
