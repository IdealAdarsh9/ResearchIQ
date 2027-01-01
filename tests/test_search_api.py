import math
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from researchiq.core.config import settings
from researchiq.main import app
from researchiq.models import (
    ChunkEmbedding,
    Document,
    DocumentChunk,
    DocumentVersion,
    User,
)
from researchiq.services import retrieval_service
from researchiq.services.embedding_provider import get_embedding_provider
from researchiq.services.exceptions import EmbeddingProviderError
from researchiq.services.users import get_or_create_dev_user

pytestmark = pytest.mark.anyio

URL = "/api/v1/search/semantic"


def vector(similarity):
    """A unit vector with the given cosine similarity to the fake query."""
    return [similarity, math.sqrt(1 - similarity**2)] + [0.0] * 766


class FakeProvider:
    name = "gemini"
    dimensions = 768

    def __init__(self):
        self.model = settings.embedding_model
        self.queries = []
        self.fail = False

    async def embed_query(self, query):
        self.queries.append(query)
        if self.fail:
            raise EmbeddingProviderError("Embedding provider request failed.")
        return vector(1.0)


@pytest.fixture
def provider(client):
    fake = FakeProvider()
    app.dependency_overrides[get_embedding_provider] = lambda: fake
    return fake


async def add_document(
    db, similarities, owner=None, status="completed", model=None, content=None
):
    owner = owner or await get_or_create_dev_user(db)
    version = DocumentVersion(version=1, file_hash="0" * 64, pages=[])
    document = Document(
        owner_id=owner.id,
        title="research",
        filename=f"{uuid.uuid4()}.pdf",
        status=status,
        versions=[version],
    )
    db.add(document)
    await db.flush()
    await add_chunks(db, document, version, similarities, model, content)
    return document


async def add_chunks(db, document, version, similarities, model=None, content=None):
    for index, similarity in enumerate(similarities):
        chunk = DocumentChunk(
            document_id=document.id,
            document_version_id=version.id,
            chunk_index=index,
            content=content if content is not None else f"similarity {similarity}",
            token_count=3,
            page_start=index + 1,
            page_end=index + 1,
            chunk_metadata={},
        )
        db.add(chunk)
        await db.flush()
        db.add(
            ChunkEmbedding(
                chunk_id=chunk.id,
                provider="gemini",
                model=model or settings.embedding_model,
                dimensions=768,
                embedding=vector(similarity),
            )
        )
    await db.commit()


async def other_user(db):
    user = User(email="other@example.com", full_name="Other")
    db.add(user)
    await db.commit()
    return user


async def search(client, **body):
    return await client.post(URL, json={"query": "findings", **body})


async def test_results_are_ranked_with_similarity_and_pages(client, db, provider):
    # Read IDs before searching: its rollback expires objects in this shared session.
    document_id = str((await add_document(db, [0.2, 0.9, 0.5])).id)
    body = (await search(client, query="  findings  ")).json()

    assert body["query"] == "findings" and provider.queries == ["findings"]
    assert body["total"] == 3
    assert [r["chunk_index"] for r in body["results"]] == [1, 2, 0]
    assert [r["similarity"] for r in body["results"]] == pytest.approx(
        [0.9, 0.5, 0.2], abs=1e-5
    )
    first = body["results"][0]
    assert first["document_id"] == document_id
    assert first["document_name"] == "research.pdf"
    assert (first["page_number"], first["page_end"]) == (2, 2)


async def test_top_k_and_document_filter(client, db, provider):
    await add_document(db, [0.9, 0.8])
    second_id = str((await add_document(db, [0.3, 0.2])).id)

    assert (await search(client, top_k=3)).json()["total"] == 3
    body = (await search(client, document_id=second_id)).json()
    assert {r["document_id"] for r in body["results"]} == {second_id}
    assert body["total"] == 2


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 2001},
        {"query": "q", "top_k": 0},
        {"query": "q", "top_k": 51},
        {"query": "q", "document_id": "nope"},
        {},
    ],
)
async def test_invalid_requests(client, provider, body):
    assert (await client.post(URL, json=body)).status_code == 422
    assert provider.queries == []


async def test_only_usable_chunks_are_returned(client, db, provider):
    await add_document(db, [0.9], model="old-model")
    await add_document(db, [0.9], status="failed")
    await add_document(db, [0.9], content="  \n ")
    assert (await search(client)).json() == {
        "query": "findings",
        "results": [],
        "total": 0,
    }


async def test_old_document_versions_are_ignored(client, db, provider):
    document = await add_document(db, [0.9])
    newer = DocumentVersion(
        document_id=document.id, version=2, file_hash="1" * 64, pages=[]
    )
    db.add(newer)
    await db.flush()
    await add_chunks(db, document, newer, [0.4])

    [result] = (await search(client)).json()["results"]
    assert result["similarity"] == pytest.approx(0.4, abs=1e-5)


async def test_ownership_and_missing_documents(client, db, provider):
    hidden_id = (await add_document(db, [0.99], owner=await other_user(db))).id

    assert (await search(client)).json()["total"] == 0
    for document_id in (hidden_id, uuid.uuid4()):
        response = await search(client, document_id=str(document_id))
        assert response.status_code == 404
    assert len(provider.queries) == 1  # nothing embedded for rejected requests


async def test_other_users_vectors_do_not_crowd_out_results(client, db, provider):
    """Forces the HNSW index, where filtering happens after the index scan."""
    # Distinct vectors: pgvector merges identical ones into a single graph node.
    closer = [0.9 + i / 2000 for i in range(120)]
    await add_document(db, closer, owner=await other_user(db))
    await add_document(db, [0.5, 0.4, 0.3])
    for setting in ("enable_seqscan", "enable_sort", "enable_bitmapscan"):
        await db.execute(text(f"SET {setting} = off"))

    assert (await search(client, top_k=3)).json()["total"] == 3


async def test_provider_failure_is_502(client, provider):
    provider.fail = True
    response = await search(client)
    assert response.status_code == 502


async def test_database_failure_is_a_safe_503(client, provider, monkeypatch):
    async def broken(*args):
        raise OperationalError("SELECT secret", {}, Exception("password=hunter2"))

    monkeypatch.setattr(retrieval_service, "_nearest_chunks", broken)
    response = await search(client)
    assert response.status_code == 503
    assert response.json() == {"detail": "Search is temporarily unavailable."}


async def test_missing_credentials_is_503(client):
    assert (await search(client)).status_code == 503
