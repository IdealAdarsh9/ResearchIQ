import uuid

import pytest
from sqlalchemy import func, select

from researchiq.models import Document, DocumentChunk, DocumentVersion, User
from researchiq.services.users import get_or_create_dev_user

pytestmark = pytest.mark.anyio

URL = "/api/v1/documents"


async def make_document(db, status="completed", owner=None):
    owner = owner or await get_or_create_dev_user(db)
    text = " ".join(f"word{i}" for i in range(2000))
    document = Document(
        owner_id=owner.id,
        title="t",
        filename=f"{uuid.uuid4()}.pdf",
        status=status,
        versions=[
            DocumentVersion(
                version=1, file_hash="0" * 64, pages=[{"page": 1, "text": text}]
            )
        ],
    )
    db.add(document)
    await db.commit()
    return document


async def test_missing_document(client):
    response = await client.post(f"{URL}/{uuid.uuid4()}/chunk")
    assert response.status_code == 404


async def test_other_users_document_is_hidden(client, db):
    other = User(email="other@example.com", full_name="Other")
    db.add(other)
    await db.commit()
    document = await make_document(db, owner=other)
    assert (await client.post(f"{URL}/{document.id}/chunk")).status_code == 404
    assert (await client.get(f"{URL}/{document.id}/chunks")).status_code == 404


async def test_unprocessed_document(client, db):
    document = await make_document(db, status="pending")
    assert (await client.post(f"{URL}/{document.id}/chunk")).status_code == 409


async def test_persistence_order_and_repeat_requests(client, db):
    document = await make_document(db)
    empty = (await client.get(f"{URL}/{document.id}/chunks")).json()
    assert empty["total"] == 0 and empty["chunks"] == []

    first = (await client.post(f"{URL}/{document.id}/chunk")).json()
    second = (await client.post(f"{URL}/{document.id}/chunk")).json()
    assert first["created"] is True and second["created"] is False
    assert first["chunk_count"] == second["chunk_count"] > 1

    stored = await db.scalar(select(func.count()).select_from(DocumentChunk))
    assert stored == first["chunk_count"]

    listed = (await client.get(f"{URL}/{document.id}/chunks")).json()
    assert listed["version"] == 1
    assert [c["chunk_index"] for c in listed["chunks"]] == list(range(stored))
    chunk = listed["chunks"][0]
    assert chunk["page_start"] == 1 and chunk["token_count"] <= 800
    assert chunk["metadata"]["tokenizer"] == "cl100k_base"
