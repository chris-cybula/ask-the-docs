# Fake Claude for tests
# Answers the Anthropic Messages API through an httpx2 MockTransport, so the real SDK builds and parses every request and
# nothing leaves the computer. Records each request body, replies with a set text, stop reason and token counts, or fails
# with a set HTTP status or a dropped connection. Streaming requests get the same reply as Server-Sent Events, the text in
# small pieces, and can end with an error event after a set number of pieces. ScriptedClaude replies with a set list of turns
# (tool calls or text, one per request), for agent mode. swap_claude() makes the API use a fake Claude
# and no Voyage (search then runs on keywords).

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx2
from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.claude import ClaudeClient
from app.main import app, get_claude, get_voyage
from app.voyage import VoyageClient


class FakeClaude:
    def __init__(
        self,
        text: str = "Create a Block List Data Type [1].",
        stop_reason: str = "end_turn",
        input_tokens: int = 1000,
        output_tokens: int = 200,
        status: int | None = None,
        drop_connection: bool = False,
        error_after_pieces: int | None = None,
    ) -> None:
        self.text = text
        self.stop_reason = stop_reason
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.status = status
        self.drop_connection = drop_connection
        self.error_after_pieces = error_after_pieces
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        if self.drop_connection:
            raise httpx2.ReadError("fake dropped connection", request=request)
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status is not None:
            return httpx2.Response(
                self.status,
                json={
                    "type": "error",
                    "error": {"type": "api_error", "message": "fake outage"},
                },
            )
        if body.get("stream"):
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=self.event_stream(body["model"]).encode("utf-8"),
            )
        return httpx2.Response(
            200,
            json={
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": self.text}],
                "stop_reason": self.stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            },
        )

    def client(
        self, database: async_sessionmaker[AsyncSession], budget: Decimal = Decimal(5)
    ) -> ClaudeClient:
        anthropic_client = AsyncAnthropic(
            api_key="sk-ant-test-key",
            http_client=DefaultAsyncHttpxClient(transport=httpx2.MockTransport(self.handle)),
            max_retries=0,
        )
        return ClaudeClient(anthropic_client, database, budget)

    def pieces(self) -> list[str]:
        return [
            self.text[start : start + PIECE_CHARS]
            for start in range(0, len(self.text), PIECE_CHARS)
        ]

    def event_stream(self, model: str) -> str:
        events: list[tuple[str, dict[str, Any]]] = [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_fake",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": self.input_tokens,
                            "output_tokens": 1,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0,
                        },
                    },
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
        ]
        for number, piece in enumerate(self.pieces()):
            if number == self.error_after_pieces:
                events.append(
                    (
                        "error",
                        {
                            "type": "error",
                            "error": {"type": "overloaded_error", "message": "Overloaded"},
                        },
                    )
                )
                return sse(events)
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": piece},
                    },
                )
            )
        events += [
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": self.output_tokens},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
        return sse(events)


PIECE_CHARS = 8


class ScriptedClaude(FakeClaude):
    def __init__(self, turns: list[list[dict[str, Any]]]) -> None:
        super().__init__()
        self.turns = turns

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        content = self.turns[min(len(self.requests), len(self.turns)) - 1]
        calls_tools = any(block["type"] == "tool_use" for block in content)
        return httpx2.Response(
            200,
            json={
                "id": f"msg_fake_{len(self.requests)}",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": content,
                "stop_reason": "tool_use" if calls_tools else "end_turn",
                "stop_sequence": None,
                "usage": {
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            },
        )


def search_call(query: str, call_id: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": "search_docs", "input": {"query": query}}


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def sse(events: list[tuple[str, dict[str, Any]]]) -> str:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


async def no_voyage() -> AsyncIterator[VoyageClient | None]:
    yield None


def swap_claude(
    fake: FakeClaude, database: async_sessionmaker[AsyncSession], budget: Decimal = Decimal(5)
) -> None:
    async def fake_claude() -> ClaudeClient:
        return fake.client(database, budget)

    app.dependency_overrides[get_claude] = fake_claude
    app.dependency_overrides[get_voyage] = no_voyage
