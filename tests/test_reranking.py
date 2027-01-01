import json
import math
import uuid

import httpx
import pytest
from test_hybrid_search import make
from test_search_api import FakeProvider, other_user

from researchiq.core.config import settings
from researchiq.main import app
from researchiq.schemas.search import HybridSearchResult
from researchiq.services import reranker_provider as module
from researchiq.services.embedding_provider import get_embedding_provider
from researchiq.services.exceptions import (
    RerankerConfigurationError,
    RerankerProviderError,
    RerankerTimeoutError,
)
from researchiq.services.reranking_service import rerank

pytestmark = pytest.mark.anyio

URL = "/api/v1/search/reranked"


def candidate(content, chunk_id=None, index=0):
    return HybridSearchResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name="research.pdf",
        content=content,
        rrf_score=0.03 - index / 1000,
        semantic_rank=index + 1,
        keyword_rank=None,
        page_number=2,
        page_end=3,
        chunk_index=index,
    )


class FakeReranker:
    """Scores each document by the number it ends with."""

    def __init__(self, scores=None, error=None):
        self.calls = []
        self.scores = scores
        self.error = error

    async def rerank(self, query, documents):
        self.calls.append((query, documents))
        if self.error:
            raise self.error
        if self.scores is not None:
            return [module.RerankScore(i, s) for i, s in self.scores]
        return [
            module.RerankScore(i, int(d.split()[-1]) / 10)
            for i, d in enumerate(documents)
        ]


async def test_orders_by_score_and_preserves_metadata():
    items = [candidate(f"text {n}", index=i) for i, n in enumerate([2, 9, 5])]
    results = await rerank("q", items, FakeReranker(), top_k=2)
    assert [r.rerank_score for r in results] == [0.9, 0.5]
    assert results[0].model_dump(exclude={"rerank_score"}) == items[1].model_dump()


async def test_empty_candidates_skip_the_provider():
    fake = FakeReranker()
    assert await rerank("q", [], fake, 5) == []
    assert await rerank("q", [candidate("  ")], fake, 5) == []
    assert fake.calls == []


async def test_duplicates_are_sent_and_returned_once():
    first = candidate("text 1")
    fake = FakeReranker()
    results = await rerank("q", [first, first, candidate("text 2")], fake, 5)
    assert len(fake.calls[0][1]) == 2
    assert len({r.chunk_id for r in results}) == len(results) == 2


async def test_candidate_and_payload_limits(monkeypatch):
    monkeypatch.setattr(settings, "reranker_max_candidates", 3)
    monkeypatch.setattr(settings, "reranker_max_document_chars", 10)
    fake = FakeReranker(scores=[(0, 0.1), (1, 0.2), (2, 0.3)])
    items = [candidate("x" * 50, index=i) for i in range(6)]
    results = await rerank("q", items, fake, 5)
    assert fake.calls[0][1] == ["x" * 10] * 3
    assert results[0].content == "x" * 50  # the full text is returned

    monkeypatch.setattr(settings, "reranker_max_total_chars", 25)
    fake = FakeReranker(scores=[(0, 0.1), (1, 0.2)])
    assert len(await rerank("q", items, fake, 5)) == 2


@pytest.mark.parametrize(
    "scores",
    [
        [(0, 0.5)],  # one missing
        [(0, 0.5), (0, 0.4)],  # repeated index
        [(0, 0.5), (2, 0.4)],  # out of range
        [(0, 0.5), (-1, 0.4)],
        [(0, math.nan), (1, 0.4)],
        [(0, math.inf), (1, 0.4)],
    ],
)
async def test_invalid_scores_are_rejected(scores):
    with pytest.raises(RerankerProviderError):
        await rerank(
            "q", [candidate("a"), candidate("b")], FakeReranker(scores=scores), 2
        )


def cohere(handler, retries=1):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return module.CohereRerankerProvider(client, "secret-key", "model-x", retries)


@pytest.fixture
def no_sleep(monkeypatch):
    async def instant(_):
        pass

    monkeypatch.setattr(module.asyncio, "sleep", instant)


async def test_cohere_request_and_response():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200, json={"results": [{"index": 0, "relevance_score": 0.7}]}
        )

    assert await cohere(handler).rerank("q", ["doc"]) == [module.RerankScore(0, 0.7)]
    assert str(seen[0].url) == "https://api.cohere.com/v2/rerank"
    assert seen[0].headers["authorization"] == "Bearer secret-key"
    assert json.loads(seen[0].content) == {
        "model": "model-x",
        "query": "q",
        "documents": ["doc"],
    }


@pytest.mark.parametrize(("status", "calls"), [(401, 1), (429, 2), (503, 2)])
async def test_cohere_api_failure_is_safe(status, calls, no_sleep):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json={"message": "secret-key leaked text"})

    with pytest.raises(RerankerProviderError) as caught:
        await cohere(handler).rerank("q", ["doc"])
    assert len(seen) == calls
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ReadTimeout, RerankerTimeoutError),
        (httpx.ConnectError, RerankerProviderError),
    ],
)
async def test_cohere_network_failures(failure, expected, no_sleep):
    def handler(request):
        raise failure("boom", request=request)

    with pytest.raises(expected):
        await cohere(handler).rerank("q", ["doc"])


@pytest.mark.parametrize(
    "body",
    [
        "not json",
        "{}",
        '{"results": [{"index": "0", "relevance_score": 0.5}]}',
        '{"results": [{"index": 0, "relevance_score": NaN}]}',
        '{"results": [{"index": 0, "relevance_score": 7}]}',
        '{"results": [{"index": 0}]}',
    ],
)
async def test_cohere_invalid_responses(body):
    provider = cohere(lambda request: httpx.Response(200, content=body))
    with pytest.raises(RerankerProviderError):
        await provider.rerank("q", ["doc"])


async def test_missing_key():
    with pytest.raises(RerankerConfigurationError, match="RERANKER_API_KEY"):
        await anext(module.get_reranker_provider())


@pytest.fixture
def providers(client):
    embedding, reranker = FakeProvider(), FakeReranker()
    app.dependency_overrides[get_embedding_provider] = lambda: embedding
    app.dependency_overrides[module.get_reranker_provider] = lambda: reranker
    return embedding, reranker


async def test_endpoint_reranks_hybrid_results(client, db, providers):
    await make(db, [(0.9, "alpha 1"), (0.5, "alpha 8")])
    body = (await client.post(URL, json={"query": "alpha", "top_k": 1})).json()
    [result] = body["results"]
    assert result["content"] == "alpha 8" and result["rerank_score"] == 0.8
    assert result["semantic_rank"] == 2 and result["rrf_score"] > 0
    assert len(providers[1].calls[0][1]) == 2  # all candidates were scored


async def test_candidate_k_limits_what_is_reranked(client, db, providers):
    await make(db, [(0.9, "alpha 1"), (0.8, "alpha 2"), (0.7, "alpha 3")])
    await client.post(URL, json={"query": "alpha", "top_k": 1, "candidate_k": 2})
    assert len(providers[1].calls[0][1]) == 2


@pytest.mark.parametrize(
    "body",
    [
        {"query": " "},
        {"query": "q", "candidate_k": 51},
        {"query": "q", "top_k": 5, "candidate_k": 4},
    ],
)
async def test_invalid_requests(client, providers, body):
    assert (await client.post(URL, json=body)).status_code == 422


async def test_large_top_k_raises_the_default_candidate_k(client, providers):
    response = await client.post(URL, json={"query": "q", "top_k": 30})
    assert response.status_code == 200 and response.json()["results"] == []


async def test_ownership(client, db, providers):
    hidden = await make(db, [(0.9, "alpha 1")], owner=await other_user(db))
    assert (await client.post(URL, json={"query": "alpha"})).json()["results"] == []
    response = await client.post(
        URL, json={"query": "alpha", "document_id": str(hidden)}
    )
    assert response.status_code == 404
    assert providers[1].calls == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (RerankerProviderError("Reranking provider request failed."), 502),
        (RerankerTimeoutError("Reranking provider timed out."), 504),
    ],
)
async def test_provider_errors_map_to_status(client, db, providers, error, status):
    await make(db, [(0.9, "alpha 1")])
    providers[1].error = error
    assert (await client.post(URL, json={"query": "alpha"})).status_code == status


async def test_no_key_is_503_but_hybrid_still_works(client, providers):
    del app.dependency_overrides[module.get_reranker_provider]
    response = await client.post(URL, json={"query": "alpha"})
    assert response.status_code == 503
    assert providers[0].queries == []  # nothing was spent on embedding
    for path in ("semantic", "hybrid"):
        other = await client.post(f"/api/v1/search/{path}", json={"query": "alpha"})
        assert other.status_code == 200
