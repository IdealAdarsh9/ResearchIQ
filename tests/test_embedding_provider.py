import json

import httpx
import pytest
from google import genai
from google.genai import types
from pydantic import ValidationError

from researchiq.core.config import Settings
from researchiq.services import embedding_provider as module
from researchiq.services.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
)

pytestmark = pytest.mark.anyio

GOOD = [0.1] * 768


def provider_with(responses, retries=2):
    """Real SDK client over a fake transport, so no network or key is needed."""
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        status, vectors = responses[min(len(requests), len(responses)) - 1]
        if status != 200:
            return httpx.Response(status, json={"error": {"code": status}})
        return httpx.Response(
            200, json={"embeddings": [{"values": v} for v in vectors]}
        )

    client = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ),
    )
    provider = module.GeminiEmbeddingProvider(
        client, "gemini-embedding-2", 768, retries
    )
    return provider, requests


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_):
        pass

    monkeypatch.setattr(module.asyncio, "sleep", instant)


async def test_one_batch_request_with_separate_contents():
    provider, requests = provider_with([(200, [GOOD, GOOD])])
    assert await provider.embed_documents([("T", "a"), ("T", "b")]) == [GOOD, GOOD]
    [request] = requests
    sent = [r["content"]["parts"][0]["text"] for r in request["requests"]]
    assert sent == ["title: T | text: a", "title: T | text: b"]
    assert request["requests"][0]["outputDimensionality"] == 768


async def test_query_uses_the_retrieval_task_prefix():
    provider, requests = provider_with([(200, [GOOD])])
    assert await provider.embed_query("what is RAG?") == GOOD
    [sent] = requests[0]["requests"]
    assert sent["content"]["parts"][0]["text"] == (
        "task: search result | query: what is RAG?"
    )
    assert sent["outputDimensionality"] == 768


async def test_rate_limit_is_retried():
    provider, requests = provider_with([(429, []), (200, [GOOD])])
    assert await provider.embed_documents([("T", "a")]) == [GOOD]
    assert len(requests) == 2


@pytest.mark.parametrize(("status", "calls"), [(400, 1), (401, 1), (503, 3)])
async def test_failures(status, calls):
    provider, requests = provider_with([(status, [])])
    with pytest.raises(EmbeddingProviderError):
        await provider.embed_documents([("T", "a")])
    assert len(requests) == calls


@pytest.mark.parametrize("vectors", [[[0.1] * 10], [GOOD, GOOD], [[0.0] * 768]])
async def test_invalid_responses_are_rejected(vectors):
    provider, _ = provider_with([(200, vectors)])
    with pytest.raises(EmbeddingProviderError):
        await provider.embed_documents([("T", "a")])


async def test_network_failure_from_the_default_client_is_handled():
    """Uses the SDK's own HTTP library; port 9 refuses the connection."""
    client = genai.Client(
        api_key="test",
        http_options=types.HttpOptions(base_url="http://127.0.0.1:9"),
    )
    provider = module.GeminiEmbeddingProvider(client, "gemini-embedding-2", 768, 1)
    with pytest.raises(EmbeddingProviderError):
        await provider.embed_documents([("T", "a")])
    await client.aio.aclose()


async def test_missing_key_is_a_clear_error():
    with pytest.raises(EmbeddingConfigurationError, match="EMBEDDING_API_KEY"):
        await anext(module.get_embedding_provider())


def test_dimensions_must_match_the_column():
    with pytest.raises(ValidationError):
        Settings(embedding_dimensions=1536)
