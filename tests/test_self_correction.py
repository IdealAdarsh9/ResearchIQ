import asyncio
import json
import uuid

import pytest
from test_agentic import analysis
from test_hybrid_search import make
from test_reranking import FakeReranker
from test_search_api import FakeProvider, other_user

from researchiq.api.routes.rag import get_llm_service, get_optional_reranker
from researchiq.core.config import settings
from researchiq.main import app
from researchiq.schemas.agentic import Evaluation, RetrievalPlan
from researchiq.schemas.search import AssembledContext, ContextSource, OmittedChunks
from researchiq.services import hybrid_search_service
from researchiq.services.embedding_provider import get_embedding_provider
from researchiq.services.exceptions import (
    EmbeddingProviderError,
    EvaluationError,
    LLMProviderError,
)
from researchiq.services.llm_service import Completion
from researchiq.services.query_analysis_service import ANALYSIS_PROMPT
from researchiq.services.retrieval_evaluation_service import (
    EVALUATION_PROMPT,
    evaluate_context,
)
from researchiq.services.retry_planner_service import plan_retry

pytestmark = pytest.mark.anyio

ASK = "/api/v1/rag/agentic/ask"
EVALUATE = "/api/v1/rag/agentic/evaluate"


def judgement(**changes):
    values = {
        "relevance": 0.9,
        "coverage": 0.9,
        "sufficient": True,
        "missing_information": [],
        "supporting_source_ids": [1],
        "retry_likely_to_help": False,
        "improved_query": None,
    }
    return values | changes


PARTIAL = judgement(
    coverage=0.4,
    sufficient=False,
    missing_information=["key rotation"],
    retry_likely_to_help=True,
    improved_query="alpha key rotation",
)


class FakeLLM:
    model = "fake-model"

    def __init__(self):
        self.judgements = [judgement()]  # one per attempt; the last repeats
        self.evaluations = []
        self.answers = []
        self.answer = "Rotated [Source 1]."
        self.strategy_is_semantic = False

    async def complete(self, prompt, system_prompt, max_tokens):
        if system_prompt == ANALYSIS_PROMPT:
            exact = not self.strategy_is_semantic
            return Completion(json.dumps(analysis(exact_match_important=exact)), False)
        if system_prompt == EVALUATION_PROMPT:
            self.evaluations.append(prompt)
            index = min(len(self.evaluations), len(self.judgements)) - 1
            item = self.judgements[index]
            if isinstance(item, Exception):
                raise item
            return Completion(
                item if isinstance(item, str) else json.dumps(item), False
            )
        self.answers.append(prompt)
        return Completion(self.answer, False)


@pytest.fixture
def providers(client):
    embedding, llm = FakeProvider(), FakeLLM()
    app.dependency_overrides[get_embedding_provider] = lambda: embedding
    app.dependency_overrides[get_llm_service] = lambda: llm
    app.dependency_overrides[get_optional_reranker] = FakeReranker
    return embedding, llm


async def ask(client, url=ASK, **body):
    return await client.post(url, json={"query": "alpha", **body})


async def seeded(db):
    return await make(db, [(0.9, "alpha signing 8"), (None, "alpha rotation 2")])


async def test_sufficient_evidence_is_answered_without_retry(client, db, providers):
    await seeded(db)
    body = (await ask(client)).json()
    assert body["status"] == "answered" and body["evaluation"]["sufficient"]
    assert (body["retrieval_attempts"], body["retry_performed"]) == (1, False)
    assert body["retry_reason"] is None and len(providers[1].answers) == 1


@pytest.mark.parametrize(
    ("changes", "issue"),
    [
        ({"relevance": 0.2}, "low_relevance"),
        ({"coverage": 0.5}, "low_coverage"),
        ({"sufficient": False}, "evaluator_insufficient"),
        ({"supporting_source_ids": []}, "no_supporting_sources"),
        ({"supporting_source_ids": [99]}, "no_supporting_sources"),
    ],
)
async def test_server_rejects_weak_evidence(client, db, providers, changes, issue):
    await seeded(db)
    providers[1].judgements = [judgement(**changes)]
    body = (await ask(client)).json()
    assert body["status"] == "insufficient_context" and body["citations"] == []
    assert issue in body["evaluation"]["issues"]
    assert not body["evaluation"]["sufficient"] and body["sources"]
    assert providers[1].answers == []


@pytest.mark.parametrize("available", [True, False])
async def test_retry_reranks_when_it_can(client, db, providers, available):
    await seeded(db)
    if not available:
        app.dependency_overrides[get_optional_reranker] = lambda: None
    providers[1].strategy_is_semantic = True  # first plan skips reranking
    providers[1].judgements = [PARTIAL, judgement()]
    body = (await ask(client)).json()
    assert body["plan"]["use_reranking"] is available
    assert body["executed"]["reranked"] is available


async def test_successful_retry_keeps_useful_evidence(client, db, providers):
    embedding, llm = providers
    await seeded(db)
    llm.judgements = [PARTIAL, judgement()]
    body = (await ask(client)).json()

    assert body["status"] == "answered"
    assert (body["retrieval_attempts"], body["retry_performed"]) == (2, True)
    assert body["retry_reason"] == "low_coverage"
    assert embedding.queries == ["alpha", "alpha key rotation"]
    assert body["retrieval_query"] == "alpha key rotation"
    assert body["query"] == "alpha"
    # Both evaluations and the answer are about the original question.
    assert all(p.endswith("Question: alpha") for p in llm.evaluations)
    assert "Question: alpha\n" in llm.answers[0]
    assert "alpha signing 8" in llm.answers[0]  # carried from the first attempt
    [citation] = body["citations"]
    assert citation["chunk_id"] == body["sources"][0]["chunk_id"]


async def test_retry_switches_semantic_to_hybrid(client, db, providers):
    await seeded(db)
    providers[1].strategy_is_semantic = True
    providers[1].judgements = [PARTIAL, judgement()]
    body = (await ask(client)).json()
    assert (body["initial_strategy"], body["final_strategy"]) == ("semantic", "hybrid")
    assert body["plan"]["strategy"] == "hybrid"
    assert any(s["keyword_rank"] for s in body["sources"])


@pytest.mark.parametrize(("retries", "attempts"), [(0, 1), (1, 2), (2, 3)])
async def test_retry_limit(client, db, providers, monkeypatch, retries, attempts):
    await seeded(db)
    monkeypatch.setattr(settings, "max_retrieval_retries", retries)
    providers[1].judgements = [
        PARTIAL,
        PARTIAL | {"improved_query": "alpha rotation schedule"},
    ]
    body = (await ask(client)).json()
    assert body["retrieval_attempts"] == attempts == len(providers[1].evaluations)
    assert body["status"] == "insufficient_context"
    assert providers[1].answers == []


async def test_empty_retrieval_is_not_retried_or_evaluated(client, providers):
    body = (await ask(client)).json()
    assert body["status"] == "no_results" and body["evaluation"] is None
    assert body["retrieval_attempts"] == 1
    assert providers[1].evaluations == [] and providers[1].answers == []


@pytest.mark.parametrize(
    "failure", [LLMProviderError("failed"), "not json", "embedding"]
)
async def test_retry_failure_stays_unanswered(client, db, providers, failure):
    embedding, llm = providers
    await seeded(db)
    llm.judgements = [PARTIAL]
    if failure == "embedding":
        original = embedding.embed_query

        async def second_call_fails(query):
            if embedding.queries:
                raise EmbeddingProviderError("failed")
            return await original(query)

        embedding.embed_query = second_call_fails
    else:
        llm.judgements = [PARTIAL, failure]
    body = (await ask(client)).json()
    assert body["status"] == "insufficient_context" and body["citations"] == []
    assert body["executed"]["fallbacks"] == ["retry_failed"]
    assert body["retrieval_attempts"] == 2 and llm.answers == []


async def test_empty_retry_keeps_the_first_evidence(client, db, providers):
    llm = providers[1]
    await seeded(db)
    llm.judgements = [PARTIAL | {"supporting_source_ids": []}]
    real = hybrid_search_service.hybrid_search

    async def nothing_on_retry(db, owner, query, *args):
        return [] if query != "alpha" else await real(db, owner, query, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hybrid_search_service, "hybrid_search", nothing_on_retry)
        body = (await ask(client)).json()
    assert body["status"] == "insufficient_context" and body["sources"]
    assert body["retrieval_attempts"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        LLMProviderError("failed"),
        "I think it is fine.",
        "{}",
        judgement(relevance=1.5),
        judgement(coverage="high"),
        judgement(sufficient="yes"),
        judgement(document_id=str(uuid.uuid4())),
        judgement(missing_information=["x"] * 11),
    ],
)
async def test_unusable_evaluation_never_answers(client, db, providers, bad):
    await seeded(db)
    providers[1].judgements = [bad]
    response = await ask(client)
    assert response.status_code == 502
    assert response.json() == {
        "detail": "The retrieved evidence could not be evaluated."
    }
    assert providers[1].answers == []


async def test_evaluation_timeout(monkeypatch):
    class Slow:
        async def complete(self, *args, **kwargs):
            await asyncio.sleep(5)

    monkeypatch.setattr(settings, "evaluation_timeout_seconds", 0.01)
    with pytest.raises(EvaluationError):
        await evaluate_context("q", context(), Slow())


def context(sources=1, over_budget=0):
    source = ContextSource(
        source_id=1,
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_name="d.pdf",
        page_number=1,
        page_end=1,
        chunk_index=0,
        rerank_score=None,
        rrf_score=None,
        semantic_rank=1,
        keyword_rank=None,
    )
    return AssembledContext(
        query="q",
        context="c",
        sources=[source] * sources,
        total_chunks=sources,
        total_tokens=1,
        max_tokens=3000,
        ordering="relevance",
        omitted=OmittedChunks(over_budget=over_budget),
    )


def test_retry_planner_limits_and_filters(monkeypatch):
    monkeypatch.setattr(settings, "agentic_max_candidates", 18)
    document_id = uuid.uuid4()
    plan = RetrievalPlan(
        strategy="hybrid",
        top_k=8,
        candidate_k=15,
        use_reranking=True,
        max_context_tokens=3000,
        document_id=document_id,
    )
    weak = Evaluation(**PARTIAL, issues=["low_coverage"])
    retry = plan_retry("alpha", plan, context(), weak)
    assert (retry.plan.top_k, retry.plan.candidate_k) == (10, 18)
    assert retry.plan.document_id == document_id
    assert retry.plan.max_context_tokens == settings.context_max_tokens

    no_hope = weak.model_copy(update={"retry_likely_to_help": False})
    assert plan_retry("alpha", plan, context(), no_hope) is None
    assert plan_retry("alpha", plan, context(sources=0), None) is None
    assert plan_retry("a", plan, context(0, over_budget=2), None).reason == (
        "over_budget"
    )
    vague = weak.model_copy(
        update={"improved_query": None, "missing_information": [], "relevance": 0.1}
    )
    assert plan_retry("alpha", plan, context(), vague).plan.strategy == "semantic"


async def test_evaluate_endpoint_generates_no_answer(client, db, providers):
    await seeded(db)
    providers[1].judgements = [PARTIAL, judgement()]
    body = (await ask(client, EVALUATE)).json()
    assert body["verdict"] == "sufficient" and body["retrieval_attempts"] == 2
    assert "answer" not in body and providers[1].answers == []
    assert body["sources"] and body["context_tokens"] > 0


async def test_ownership_survives_retry(client, db, providers):
    hidden = await make(db, [(0.9, "alpha secret 9")], owner=await other_user(db))
    mine = await seeded(db)
    providers[1].judgements = [
        PARTIAL | {"improved_query": f"alpha secret document {hidden}"}
    ]
    body = (await ask(client, document_id=str(mine))).json()
    assert body["retrieval_attempts"] == 2
    assert {s["document_id"] for s in body["sources"]} == {str(mine)}
    assert all("alpha secret 9" not in p for p in providers[1].evaluations)
    for url in (ASK, EVALUATE):
        response = await ask(client, url, document_id=str(hidden))
        assert response.status_code == 404
