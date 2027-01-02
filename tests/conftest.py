"""Database tests use a separate database and roll back after every test."""

import os

import asyncpg
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import make_url, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

import researchiq.models  # noqa: F401  (registers tables)
from researchiq.core import observability
from researchiq.core.config import settings
from researchiq.database.base import Base
from researchiq.database.session import get_db
from researchiq.main import app


def _test_url():
    if url := os.getenv("TEST_DATABASE_URL"):
        return make_url(url)
    url = make_url(settings.database_url)
    return url.set(database=f"{url.database}_test")


@pytest.fixture(autouse=True)
def no_real_credentials(monkeypatch):
    """Tests must never reach a paid API with the developer's key."""
    monkeypatch.setattr(settings, "embedding_api_key", None)
    monkeypatch.setattr(settings, "langfuse_enabled", False)
    observability.reset()
    monkeypatch.setattr(settings, "groq_api_key", None)
    monkeypatch.setattr(settings, "reranker_api_key", None)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def db():
    url = _test_url()
    if url.database == make_url(settings.database_url).database:
        pytest.fail("The test database must differ from the development database.")
    engine = create_async_engine(url)
    try:
        async with engine.connect() as probe:
            await probe.execute(text("select 1"))
    except (OSError, SQLAlchemyError, asyncpg.PostgresError) as error:
        await engine.dispose()
        pytest.skip(f"Test database unavailable: {type(error).__name__}")

    async with engine.connect() as connection:
        transaction = await connection.begin()
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.run_sync(Base.metadata.create_all)
        # Commits inside the app only release savepoints within this transaction.
        async with AsyncSession(
            bind=connection,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        ) as session:
            yield session
        await transaction.rollback()
    await engine.dispose()


@pytest.fixture
async def client(db):
    async def override():
        yield db

    app.dependency_overrides[get_db] = override
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as http:
        yield http
    app.dependency_overrides.clear()
