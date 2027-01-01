import uuid

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.exc import OperationalError
from test_search_api import FakeProvider, add_document, other_user, vector

from researchiq.main import app
from researchiq.models import ChunkEmbedding, DocumentChunk, User
from researchiq.services import keyword_search_service
from researchiq.services.embedding_provider import get_embedding_provider
from researchiq.services.exceptions import RetrievalError
from researchiq.services.hybrid_search_service import (
    hybrid_search,
    reciprocal_rank_fusion,
)
from researchiq.services.keyword_search_service import keyword_search
from researchiq.services.users import get_or_create_dev_user

pytestmark = pytest.mark.anyio

URL = "/api/v1/search/hybrid"


@pytest.fixture
def provider(client):
    fake = FakeProvider()
    app.dependency_overrides[get_embedding_provider] = lambda: fake
    return fake


async def make(db, chunks, **kwargs):
    """Create a document from (similarity, content); None means not embedded."""
    similarities = [s if s is not None else 0.0 for s, _ in chunks]
    document = await add_document(db, similarities, **kwargs)
    document_id = document.id
    rows = list(
        await db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )
    )
    for row, (similarity, content) in zip(rows, chunks, strict=True):
        row.content = content
        if similarity is None:
            embedding = await db.scalar(
                select(ChunkEmbedding).where(ChunkEmbedding.chunk_id == row.id)
            )
            await db.delete(embedding)
    await db.commit()
    return document_id


async def owner(db):
    return (await get_or_create_dev_user(db)).id


async def contents(db, query, **kwargs):
    rows = await keyword_search(db, await owner(db), query, 10, **kwargs)
    return [row.content for row in rows]


def test_rrf_formula_deduplication_and_single_list_items():
    fused = reciprocal_rank_fusion([["a", "b", "a"], ["b", "c"]], k=60)
    assert [item for item, _ in fused] == ["b", "a", "c"]
    scores = dict(fused)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert reciprocal_rank_fusion([[], []], k=60) == []


async def test_keyword_finds_terms_and_ranks_fuller_matches_first(db):
    await make(
        db,
        [
            (None, "system system system system"),
            (None, "GuardForge blocks prompt injection with filters."),
            (None, "The GuardForge system prevents prompt injections."),
            (None, "Unrelated text about cooking."),
        ],
    )
    found = await contents(
        db, "How does the GuardForge system prevent prompt injection?"
    )
    assert found[0].startswith("The GuardForge system")  # every word, stemmed
    assert found[1].startswith("GuardForge blocks")
    assert len(found) == 3


async def test_keyword_technical_terms_phrases_and_exclusions(db):
    await make(
        db,
        [
            (None, "We run gpt-oss-20b for inference."),
            (None, "Reciprocal rank fusion merges lists."),
            (None, "The rank of a fusion reciprocal matrix."),
        ],
    )
    assert await contents(db, "gpt-oss-20b") == ["We run gpt-oss-20b for inference."]
    assert await contents(db, '"reciprocal rank fusion"') == [
        "Reciprocal rank fusion merges lists."
    ]
    assert await contents(db, "fusion -matrix") == [
        "Reciprocal rank fusion merges lists."
    ]


@pytest.mark.parametrize(
    "query", ["", "  ", "the and of", "or", "-matrix", "((&|!:*", "a\x00b", "zzz"]
)
async def test_keyword_handles_odd_or_unmatched_queries(db, query):
    await make(db, [(None, "Reciprocal rank fusion.")])
    assert await contents(db, query) == []


async def test_hybrid_combines_both_methods(client, db, provider):
    await make(
        db,
        [
            (0.9, "Semantically close, different wording."),
            (0.5, "GuardForge found by both methods."),
            (None, "GuardForge found by keywords only."),
        ],
    )
    body = (await client.post(URL, json={"query": "GuardForge"})).json()
    results = {r["content"]: r for r in body["results"]}

    assert body["total"] == 3 and len(provider.queries) == 1
    assert body["results"][0]["content"] == "GuardForge found by both methods."
    semantic_only = results["Semantically close, different wording."]
    keyword_only = results["GuardForge found by keywords only."]
    assert (semantic_only["semantic_rank"], semantic_only["keyword_rank"]) == (1, None)
    assert keyword_only["semantic_rank"] is None and keyword_only["keyword_rank"]
    assert semantic_only["rrf_score"] == pytest.approx(1 / 61)
    assert "similarity" not in semantic_only
    assert keyword_only["document_name"] == "research.pdf"
    assert keyword_only["page_number"] == 3


async def test_top_k_and_document_filter(client, db, provider):
    await make(db, [(0.9, "alpha one"), (0.8, "alpha two")])
    second = await make(db, [(0.1, "alpha three"), (None, "alpha four")])

    top = await client.post(URL, json={"query": "alpha", "top_k": 1})
    assert top.json()["total"] == 1
    body = (
        await client.post(URL, json={"query": "alpha", "document_id": str(second)})
    ).json()
    assert {r["document_id"] for r in body["results"]} == {str(second)}
    assert body["total"] == 2


async def test_ownership_status_and_versions_apply_to_keywords(client, db, provider):
    hidden = await make(db, [(0.9, "secret alpha")], owner=await other_user(db))
    await make(db, [(None, "alpha failed")], status="failed")

    assert (await client.post(URL, json={"query": "alpha"})).json()["results"] == []
    for document_id in (hidden, uuid.uuid4()):
        response = await client.post(
            URL, json={"query": "alpha", "document_id": str(document_id)}
        )
        assert response.status_code == 404
    assert len(provider.queries) == 1


@pytest.mark.parametrize(
    "body", [{"query": " "}, {"query": "q", "top_k": 51}, {"top_k": 1}]
)
async def test_invalid_requests(client, provider, body):
    assert (await client.post(URL, json=body)).status_code == 422
    assert provider.queries == []


async def test_provider_failure_is_502(client, provider):
    provider.fail = True
    assert (await client.post(URL, json={"query": "alpha"})).status_code == 502


async def test_keyword_database_failure_is_a_safe_503(client, provider, monkeypatch):
    def broken(*args, **kwargs):
        raise OperationalError("SELECT secret", {}, Exception("password=hunter2"))

    monkeypatch.setattr(keyword_search_service, "read_scope", broken)
    response = await client.post(URL, json={"query": "alpha"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Search is temporarily unavailable."}


async def test_callers_transaction_is_preserved(db):
    owner_id = await owner(db)
    await make(db, [(0.9, "alpha")])
    await db.execute(text("SELECT 1"))
    pending = User(email="pending@example.com", full_name="Pending")
    db.add(pending)
    transaction = db.get_transaction()
    commits = []
    event.listen(db.sync_session, "after_commit", lambda s: commits.append(1))

    assert len(await hybrid_search(db, owner_id, "alpha", FakeProvider())) == 1

    assert pending in db.new and not commits
    assert db.get_transaction() is transaction


async def test_no_transaction_during_api_call_or_afterwards(db):
    owner_id = await owner(db)
    await make(db, [(0.9, "alpha")])
    states = []

    class Probe(FakeProvider):
        async def embed_query(self, query):
            states.append(db.in_transaction())
            return vector(1.0)

    await hybrid_search(db, owner_id, "alpha", Probe())
    assert states == [False] and not db.in_transaction()


async def test_failed_keyword_query_leaves_transaction_usable(db, monkeypatch):
    owner_id = await owner(db)
    await db.execute(text("SELECT 1"))
    monkeypatch.setattr(
        keyword_search_service,
        "TEXT_SEARCH_CONFIG",
        text("'no_such_config'::regconfig"),
    )
    transaction = db.get_transaction()

    with pytest.raises(RetrievalError):
        await keyword_search(db, owner_id, '"alpha"', 5)

    assert db.get_transaction() is transaction
    assert await db.scalar(text("SELECT 1")) == 1
