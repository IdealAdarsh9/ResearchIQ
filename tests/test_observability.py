"""The real Langfuse SDK exporting to memory: no server, keys or network."""

import json
import threading
import uuid

import httpx
import pytest
from groq import AsyncGroq
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic import SecretStr
from test_hybrid_search import make
from test_reranking import FakeReranker
from test_search_api import FakeProvider
from test_self_correction import PARTIAL, analysis, judgement

from researchiq.api.routes.rag import get_llm_service, get_optional_reranker
from researchiq.core import observability
from researchiq.core.config import settings
from researchiq.main import app
from researchiq.services.embedding_provider import get_embedding_provider
from researchiq.services.llm_service import GroqLLMService
from researchiq.services.query_analysis_service import ANALYSIS_PROMPT
from researchiq.services.retrieval_evaluation_service import EVALUATION_PROMPT

pytestmark = pytest.mark.anyio

URL = "/api/v1/rag/agentic/ask"
SECRETS = (
    "QUESTION-7731",
    "PASSAGE-7731",
    "ANSWER-7731",
    "MISSING-7731",
    "KEY-7731",
)


@pytest.fixture
def exporter(monkeypatch):
    memory = InMemorySpanExporter()
    monkeypatch.setattr(settings, "langfuse_public_key", f"pk-{uuid.uuid4()}")
    monkeypatch.setattr(settings, "langfuse_secret_key", SecretStr("sk-KEY-7731"))
    monkeypatch.setattr(settings, "langfuse_base_url", "http://127.0.0.1:9")
    client = observability.build_client(span_exporter=memory)
    observability.reset(client, initialised=True)
    yield memory
    observability.shutdown()
    observability.reset()


def finished(exporter):
    observability.get_client().flush()
    return exporter.get_finished_spans()


def metadata(span):
    prefix = "langfuse.observation.metadata."
    values = {}
    for key, value in span.attributes.items():
        if key.startswith(prefix):
            try:
                values[key.removeprefix(prefix)] = json.loads(value)
            except (TypeError, ValueError):
                values[key.removeprefix(prefix)] = value
    return values


def everything(spans):
    """All text that would leave the process."""
    return json.dumps(
        [
            [
                s.name,
                dict(s.attributes),
                s.status.description,
                [(e.name, dict(e.attributes)) for e in s.events],
                dict(s.resource.attributes),
            ]
            for s in spans
        ],
        default=str,
    )


def groq_llm(monkeypatch, judgements, fail_on=None):
    """The real Groq service over a fake transport, so usage is recorded."""
    monkeypatch.setattr(settings, "groq_api_key", "gsk-KEY-7731")
    evaluations = []

    def handler(request):
        system = json.loads(request.content)["messages"][0]["content"]
        if system == ANALYSIS_PROMPT:
            stage, text = "analysis", json.dumps(analysis(exact_match_important=True))
        elif system == EVALUATION_PROMPT:
            stage = "evaluation"
            evaluations.append(1)
            text = json.dumps(judgements[min(len(evaluations), len(judgements)) - 1])
        else:
            stage, text = "answer", "ANSWER-7731 [Source 1]."
        if stage == fail_on:
            return httpx.Response(500, json={"error": {"message": "PASSAGE-7731"}})
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "total_tokens": 18,
                },
            },
        )

    service = GroqLLMService()
    service.client = AsyncGroq(
        api_key="gsk-KEY-7731",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return service


def use(service):
    app.dependency_overrides[get_llm_service] = lambda: service
    app.dependency_overrides[get_embedding_provider] = FakeProvider
    app.dependency_overrides[get_optional_reranker] = FakeReranker


async def run(client, db, **headers):
    await make(db, [(0.9, "QUESTION-7731 PASSAGE-7731 8")])
    return await client.post(URL, json={"query": "QUESTION-7731"}, headers=headers)


async def test_one_trace_covers_the_pipeline_with_metadata_only(
    client, db, exporter, monkeypatch
):
    use(
        groq_llm(
            monkeypatch,
            [PARTIAL | {"missing_information": ["MISSING-7731"]}, judgement()],
        )
    )
    response = await run(client, db, **{"X-Request-ID": "req-123"})
    assert response.json()["status"] == "answered"

    spans = finished(exporter)
    names = [s.name for s in spans]
    for stage in (
        "POST /api/v1/rag/agentic/ask",
        "query_analysis",
        "retrieval_planning",
        "retrieval.hybrid",
        "retrieval.semantic",
        "retrieval.keyword",
        "reranking",
        "context_assembly",
        "evidence_evaluation",
        "self_correction_retry",
        "answer_generation",
        "llm.completion",
    ):
        assert stage in names
    assert len({s.context.trace_id for s in spans}) == 1
    trace_id = format(spans[0].context.trace_id, "032x")
    assert response.headers["X-Trace-ID"] == trace_id
    assert response.headers["X-Request-ID"] == "req-123"

    by_name = {s.name: s for s in spans}
    root = metadata(by_name["POST /api/v1/rag/agentic/ask"])
    assert root["request_id"] == "req-123" and root["status_code"] == 200
    assert root["retrieval_attempts"] == 2 and root["final_strategy"] == "hybrid"
    assert int(metadata(by_name["context_assembly"])["context_tokens"]) > 0
    assert metadata(by_name["retrieval.hybrid"])["retrieved_chunks"] == 1
    llm = by_name["llm.completion"].attributes
    assert llm["langfuse.observation.model.name"] == settings.groq_model
    assert json.loads(llm["langfuse.observation.usage_details"])["total"] == 18

    sent = everything(spans)
    for secret in SECRETS:
        assert secret not in sent


async def test_failure_stage_is_recorded_without_messages(
    client, db, exporter, monkeypatch
):
    use(groq_llm(monkeypatch, [judgement()], fail_on="answer"))
    response = await run(client, db)
    assert response.status_code == 502

    spans = finished(exporter)
    root = next(s for s in spans if s.name.startswith("POST"))
    assert metadata(root)["failed_stage"] == "llm.completion"
    assert metadata(root)["error_type"] == "LLMProviderError"
    assert root.attributes["langfuse.observation.level"] == "ERROR"
    assert all(not s.events for s in spans)  # no recorded exceptions
    assert "PASSAGE-7731" not in everything(spans)


async def test_application_exceptions_pass_through_unchanged(exporter):
    error = ValueError("SECRET message")
    with pytest.raises(ValueError) as caught, observability.observe("stage"):
        raise error
    assert caught.value is error
    [span] = finished(exporter)
    assert span.attributes["langfuse.observation.status_message"] == "ValueError"
    assert "SECRET" not in everything([span])


async def test_untraced_routes_create_no_spans(client, exporter):
    response = await client.get("/api/v1/health")
    assert response.headers["X-Request-ID"] and "X-Trace-ID" not in response.headers
    await client.post("/api/v1/chat/sessions", json={})
    assert finished(exporter) == ()


async def test_unsafe_request_id_is_replaced(client):
    response = await client.get("/", headers={"X-Request-ID": "bad id; <x>"})
    assert len(response.headers["X-Request-ID"]) == 32


async def test_disabled_and_misconfigured_clients(monkeypatch):
    observability.reset()
    assert observability.get_client() is None
    monkeypatch.setattr(settings, "langfuse_enabled", True)
    monkeypatch.setattr(settings, "langfuse_public_key", None)
    observability.reset()
    assert observability.get_client() is None

    monkeypatch.setattr(settings, "langfuse_public_key", "pk")
    monkeypatch.setattr(settings, "langfuse_secret_key", SecretStr("sk"))

    def broken():
        raise RuntimeError("cannot start")

    monkeypatch.setattr(observability, "build_client", broken)
    observability.reset()
    assert observability.get_client() is None
    with observability.observe("stage") as span:
        span.update(anything=1)
    assert span.trace_id is None


class BrokenObservation:
    trace_id = "t"

    def update(self, **_):
        raise RuntimeError("update failed")


class BrokenManager:
    def __init__(self, fail_on):
        self.fail_on = fail_on

    def __enter__(self):
        if self.fail_on == "enter":
            raise RuntimeError("enter failed")
        return BrokenObservation()

    def __exit__(self, *_):
        raise RuntimeError("exit failed")


@pytest.mark.parametrize("fail_on", ["enter", "update_and_exit"])
async def test_broken_client_never_breaks_requests(client, db, monkeypatch, fail_on):
    class Client:
        def start_as_current_observation(self, **_):
            return BrokenManager(fail_on)

    observability.reset(Client(), initialised=True)
    use(groq_llm(monkeypatch, [judgement()]))
    response = await run(client, db)
    assert response.status_code == 200 and response.json()["status"] == "answered"
    observability.reset()


async def test_sampling_can_drop_everything(monkeypatch, exporter):
    observability.shutdown()
    monkeypatch.setattr(settings, "langfuse_sample_rate", 0.0)
    monkeypatch.setattr(settings, "langfuse_public_key", f"pk-{uuid.uuid4()}")
    memory = InMemorySpanExporter()
    client = observability.build_client(span_exporter=memory)
    observability.reset(client, initialised=True)
    with observability.observe("stage"):
        pass
    assert finished(memory) == ()


async def test_shutdown_does_not_wait_for_a_hung_client():
    release = threading.Event()

    class Hung:
        def shutdown(self):
            release.wait(10)

    observability.reset(Hung(), initialised=True)
    observability.shutdown(timeout=0.05)
    assert observability.get_client() is None
    release.set()
    observability.reset()
