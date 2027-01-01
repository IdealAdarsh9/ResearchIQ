"""Retrieval must never finish, or leak settings into, a transaction it did not open."""

import pytest
from sqlalchemy import event, select, text
from sqlalchemy.exc import SQLAlchemyError
from test_search_api import FakeProvider, add_document, vector

from researchiq.models import User
from researchiq.services.exceptions import (
    DocumentNotFoundError,
    EmbeddingProviderError,
    RetrievalError,
)
from researchiq.services.retrieval_service import semantic_search
from researchiq.services.users import get_or_create_dev_user

pytestmark = pytest.mark.anyio


async def setup(db):
    """A searchable document, then a transaction opened by the caller."""
    owner_id = (await get_or_create_dev_user(db)).id
    document = await add_document(db, [0.9, 0.5])
    await db.execute(text("SELECT 1"))
    return owner_id, document.id


def count_commits(db):
    commits = []
    event.listen(db.sync_session, "after_commit", lambda s: commits.append(1))
    return commits


async def emails(db):
    return set(await db.scalars(select(User.email)))


async def test_pending_changes_are_neither_flushed_nor_committed(db):
    owner_id, document_id = await setup(db)
    pending = User(email="pending@example.com", full_name="Pending")
    db.add(pending)
    transaction = db.get_transaction()
    commits = count_commits(db)

    results = await semantic_search(
        db, owner_id, "q", FakeProvider(), document_id=document_id
    )

    assert len(results) == 2
    assert pending in db.new and not commits
    assert db.get_transaction() is transaction


async def test_pending_user_added_with_no_open_transaction(db):
    owner_id, _ = await setup(db)
    await db.commit()
    assert not db.in_transaction()

    pending = User(email="pending@example.com", full_name="Pending")
    db.add(pending)
    assert db.in_transaction()  # add() itself opens a caller-owned transaction
    transaction = db.get_transaction()
    commits = count_commits(db)
    flushes = []
    event.listen(db.sync_session, "after_flush", lambda *args: flushes.append(1))

    await semantic_search(db, owner_id, "q", FakeProvider())

    assert pending in db.new and not flushes and not commits
    assert db.get_transaction() is transaction

    await db.rollback()  # the caller decides what happens to its work
    assert not db.in_transaction()
    assert "pending@example.com" not in await emails(db)


async def test_flushed_changes_can_still_be_rolled_back(db):
    owner_id, _ = await setup(db)
    db.add(User(email="flushed@example.com", full_name="Flushed"))
    await db.flush()

    await semantic_search(db, owner_id, "q", FakeProvider())
    await db.rollback()

    assert "flushed@example.com" not in await emails(db)


async def test_scan_setting_does_not_leak_into_callers_transaction(db):
    owner_id, _ = await setup(db)
    await db.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))

    await semantic_search(db, owner_id, "q", FakeProvider())

    assert await db.scalar(text("SHOW hnsw.iterative_scan")) == "relaxed_order"


async def test_query_runs_with_strict_order(db):
    owner_id, _ = await setup(db)
    seen = []

    def record(conn, cursor, statement, *args):
        if "iterative_scan" in statement or "<=>" in statement:
            seen.append(statement)

    connection = await db.connection()
    event.listen(connection.sync_connection, "before_cursor_execute", record)
    await semantic_search(db, owner_id, "q", FakeProvider())

    assert "strict_order" in seen[0] and "<=>" in seen[1]


class WrongSizeProvider(FakeProvider):
    async def embed_query(self, query):
        return [1.0, 0.0, 0.0]  # makes the vector query itself fail


async def test_query_error_leaves_callers_transaction_usable(db):
    owner_id, _ = await setup(db)
    db.add(User(email="flushed@example.com", full_name="Flushed"))
    await db.flush()
    transaction = db.get_transaction()

    with pytest.raises((RetrievalError, SQLAlchemyError)):
        await semantic_search(db, owner_id, "q", WrongSizeProvider())

    assert db.get_transaction() is transaction
    assert "flushed@example.com" in await emails(db)


@pytest.mark.parametrize("failure", ["provider", "missing_document"])
async def test_other_errors_keep_callers_work(db, failure):
    owner_id, _ = await setup(db)
    pending = User(email="pending@example.com", full_name="Pending")
    db.add(pending)
    provider = FakeProvider()
    provider.fail = True
    document_id = owner_id if failure == "missing_document" else None

    with pytest.raises((EmbeddingProviderError, DocumentNotFoundError)):
        await semantic_search(db, owner_id, "q", provider, document_id=document_id)

    assert pending in db.new


@pytest.mark.parametrize("provider", [FakeProvider, WrongSizeProvider])
async def test_own_transaction_is_closed(db, provider):
    owner_id, document_id = await setup(db)
    await db.commit()  # no transaction is open when search starts
    commits = count_commits(db)

    try:
        await semantic_search(db, owner_id, "q", provider(), document_id=document_id)
    except RetrievalError:
        pass

    assert not db.in_transaction() and not commits
    assert await db.scalar(text("SELECT 1")) == 1


async def test_no_transaction_is_held_during_the_api_call(db):
    owner_id, document_id = await setup(db)
    await db.commit()
    states = []

    class Probe(FakeProvider):
        async def embed_query(self, query):
            states.append(db.in_transaction())
            return vector(1.0)

    await semantic_search(db, owner_id, "q", Probe(), document_id=document_id)

    assert states == [False]
