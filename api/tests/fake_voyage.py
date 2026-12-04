# Fake Voyage AI
# Stand-ins for the embeddings endpoint behind httpx.MockTransport. FakeVoyage records requests, returns fake vectors in
# shuffled order, and can answer with chosen error codes, raise network errors, refuse one call or send vectors of the wrong
# size. QueryVoyage answers every question with one chosen vector (or chosen error codes first), for search tests, and
# direction() builds unit vectors at a given angle so tests control which chunks are nearest. RerankVoyage answers both
# endpoints: the same fixed vector for every text it embeds (counting embedding calls), and a chosen relevance score per
# document text for reranking.

import json
import math
from typing import Any

import httpx

from app.tables import EMBEDDING_DIMENSIONS


def fake_vector(text: str, dimensions: int = EMBEDDING_DIMENSIONS) -> list[float]:
    value = (sum(map(ord, text)) % 97) / 97
    return [value] * dimensions


class FakeVoyage:
    def __init__(
        self,
        failures: list[int | type[httpx.TransportError]] | None = None,
        dimensions: int = EMBEDDING_DIMENSIONS,
        refuse_call: int | None = None,
    ) -> None:
        self.failures = list(failures or [])
        self.dimensions = dimensions
        self.refuse_call = refuse_call
        self.calls = 0
        self.requests: list[dict[str, Any]] = []
        self.headers: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.calls == self.refuse_call:
            return httpx.Response(401, json={"detail": "bad key"})
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, int):
                return httpx.Response(failure, json={"detail": f"fake error {failure}"})
            raise failure("fake network error", request=request)
        body = json.loads(request.content)
        self.requests.append(body)
        self.headers.append(request.headers["Authorization"])
        data = [
            {"object": "embedding", "index": index, "embedding": fake_vector(text, self.dimensions)}
            for index, text in reversed(list(enumerate(body["input"])))
        ]
        tokens = sum(len(text) // 4 for text in body["input"])
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"total_tokens": tokens},
            },
        )

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handle))

    @property
    def texts(self) -> list[str]:
        return [text for request in self.requests for text in request["input"]]


def direction(angle_degrees: float) -> list[float]:
    angle = math.radians(angle_degrees)
    return [math.cos(angle), math.sin(angle)] + [0.0] * (EMBEDDING_DIMENSIONS - 2)


class QueryVoyage:
    def __init__(self, vector: list[float], statuses: list[int] | None = None) -> None:
        self.vector = vector
        self.statuses = list(statuses or [])
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.statuses:
            return httpx.Response(self.statuses.pop(0), json={"detail": "fake outage"})
        body = json.loads(request.content)
        self.requests.append(body)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": self.vector}],
                "model": body["model"],
                "usage": {"total_tokens": 5},
            },
        )


class RerankVoyage:
    def __init__(self, scores: dict[str, float], statuses: list[int] | None = None) -> None:
        self.scores = scores
        self.statuses = list(statuses or [])
        self.requests: list[dict[str, Any]] = []
        self.embed_calls = 0

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/embeddings"):
            self.embed_calls += 1
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": index, "embedding": direction(0)}
                        for index in range(len(body["input"]))
                    ],
                    "model": body["model"],
                    "usage": {"total_tokens": 5},
                },
            )
        if self.statuses:
            return httpx.Response(self.statuses.pop(0), json={"detail": "fake outage"})
        self.requests.append(body)
        data = [
            {"index": index, "relevance_score": self.scores.get(document, 0.0)}
            for index, document in enumerate(body["documents"])
        ]
        data.sort(key=lambda item: item["relevance_score"], reverse=True)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": body["model"],
                "usage": {"total_tokens": 42},
            },
        )
