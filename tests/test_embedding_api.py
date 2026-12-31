import uuid

import pytest
from sqlalchemy import func, select
from test_chunking_api import URL, make_document

from researchiq.core.config import settings
from researchiq.main import app
from researchiq.models import ChunkEmbedding, DocumentChunk, User
from researchiq.services.embedding_provider import get_embedding_provider
from researchiq.services.exceptions import EmbeddingProviderError

pytestmark = pytest.mark.anyio


class FakeProvider:
    name = "gemini"
    dimensions = 768

    def __init__(self):
        self.model = settings.embedding_model
        self.batches = []
        self.fail_from = None  # 1-based call number that starts failing

    async def embed_documents(self, documents):
        self.batches.append(len(documents))
        if self.fail_from and len(self.batches) >= self.fail_from:
            raise EmbeddingProviderError("Embedding provider request failed.")
        return [[float(i + 1)] + [0.0] * 767 for i in range(len(documents))]


@pytest.fixture
def provider(client, monkeypatch):
    fake = FakeProvider()
    app.dependency_overrides[get_embedding_provider] = lambda: fake
    monkeypatch.setattr(settings, "embedding_batch_size", 2)
    return fake


async def chunked_document(client, db, **kwargs):
    document = await make_document(db, **kwargs)
    count = (await client.post(f"{URL}/{document.id}/chunk")).json()["chunk_count"]
    return document, count


async def stored(db):
    return await db.scalar(select(func.count()).select_from(ChunkEmbedding))


async def test_batches_persists_and_is_idempotent(client, db, provider):
    document, count = await chunked_document(client, db)
    before = (await client.get(f"{URL}/{document.id}/embeddings")).json()
    assert before["status"] == "not_started" and before["pending_chunks"] == count

    first = (await client.post(f"{URL}/{document.id}/embed")).json()
    assert (first["created"], first["skipped"], first["failed"]) == (count, 0, 0)
    assert sum(provider.batches) == count and max(provider.batches) == 2

    calls = len(provider.batches)
    second = (await client.post(f"{URL}/{document.id}/embed")).json()
    assert (second["created"], second["skipped"]) == (0, count)
    assert len(provider.batches) == calls and await stored(db) == count

    after = (await client.get(f"{URL}/{document.id}/embeddings")).json()
    assert after["status"] == "completed" and "embedding" not in after

    row = await db.scalar(select(ChunkEmbedding).limit(1))
    assert len(row.embedding) == 768 and row.dimensions == 768


async def test_new_model_re_embeds_and_keeps_the_old(client, db, provider):
    document, count = await chunked_document(client, db)
    await client.post(f"{URL}/{document.id}/embed")
    provider.model = "another-model"
    result = (await client.post(f"{URL}/{document.id}/embed")).json()
    assert result["created"] == count and await stored(db) == 2 * count


async def test_partial_failure_resumes(client, db, provider):
    document, count = await chunked_document(client, db)
    provider.fail_from = 2
    result = (await client.post(f"{URL}/{document.id}/embed")).json()
    assert result["created"] == 2 and result["failed"] == count - 2
    status = (await client.get(f"{URL}/{document.id}/embeddings")).json()
    assert status["status"] == "partial"

    provider.fail_from = None
    retry = (await client.post(f"{URL}/{document.id}/embed")).json()
    assert (retry["created"], retry["skipped"]) == (count - 2, 2)


async def test_total_failure_is_502(client, db, provider):
    document, _ = await chunked_document(client, db)
    provider.fail_from = 1
    assert (await client.post(f"{URL}/{document.id}/embed")).status_code == 502
    assert await stored(db) == 0


async def test_empty_chunk_is_not_sent(client, db, provider):
    document, count = await chunked_document(client, db)
    chunk = await db.scalar(select(DocumentChunk).where(DocumentChunk.chunk_index == 0))
    chunk.content = "   "
    await db.commit()
    result = (await client.post(f"{URL}/{document.id}/embed")).json()
    assert result["failed"] == 1 and sum(provider.batches) == count - 1


async def test_missing_unprocessed_and_unchunked(client, db, provider):
    assert (await client.post(f"{URL}/{uuid.uuid4()}/embed")).status_code == 404
    pending = await make_document(db, status="pending")
    assert (await client.post(f"{URL}/{pending.id}/embed")).status_code == 409
    unchunked = await make_document(db)
    assert (await client.post(f"{URL}/{unchunked.id}/embed")).status_code == 409
    assert provider.batches == []


async def test_other_users_document_is_hidden(client, db, provider):
    other = User(email="other@example.com", full_name="Other")
    db.add(other)
    await db.commit()
    document = await make_document(db, owner=other)
    assert (await client.post(f"{URL}/{document.id}/embed")).status_code == 404
    assert (await client.get(f"{URL}/{document.id}/embeddings")).status_code == 404


async def test_missing_credentials_is_503(client, db):
    document = await make_document(db)
    response = await client.post(f"{URL}/{document.id}/embed")
    assert response.status_code == 503
