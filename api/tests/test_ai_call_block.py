# Tests: real AI calls are blocked
# Any request a test sends to Anthropic, Voyage AI or OpenAI fails before it leaves the computer, so tests never cost money.

import httpx
import pytest

from tests.safety import RealAiCallBlockedError

AI_URLS = [
    "https://api.anthropic.com/v1/messages",
    "https://api.voyageai.com/v1/embeddings",
    "https://api.openai.com/v1/embeddings",
]


@pytest.mark.parametrize("url", AI_URLS)
def test_sync_ai_calls_are_blocked(url: str) -> None:
    with httpx.Client() as client, pytest.raises(RealAiCallBlockedError):
        client.post(url)


@pytest.mark.anyio
@pytest.mark.parametrize("url", AI_URLS)
async def test_async_ai_calls_are_blocked(url: str) -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(RealAiCallBlockedError):
            await client.post(url)
