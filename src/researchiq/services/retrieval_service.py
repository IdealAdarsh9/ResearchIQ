"""Semantic retrieval over a user's chunk embeddings."""

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import Row, Select, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.observability import observe
from researchiq.models import ChunkEmbedding, Document, DocumentChunk, DocumentVersion
from researchiq.schemas.search import SearchResult
from researchiq.services import documents
from researchiq.services.embedding_provider import EmbeddingProvider
from researchiq.services.exceptions import RetrievalError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def read_scope(db: AsyncSession) -> AsyncIterator[None]:
    """Run reads in a savepoint that is always rolled back.

    The rollback undoes SET LOCAL and recovers from a failed statement without
    touching earlier work in the transaction. If no transaction was open, the one
    started here is ended too; a caller's transaction is left open.
    """
    owns_transaction = not db.in_transaction()
    try:
        # A connection-level savepoint: Session.begin_nested() would flush the
        # caller's pending objects.
        connection = await db.connection()
        savepoint = await connection.begin_nested()
        try:
            with db.no_autoflush:
                yield
        finally:
            await savepoint.rollback()
    finally:
        if owns_transaction:
            # Rollback never flushes. It does expire objects already loaded in
            # this session, so callers should refresh them before reuse.
            await db.rollback()


async def semantic_search(
    db: AsyncSession,
    owner_id: uuid.UUID,
    query: str,
    provider: EmbeddingProvider,
    top_k: int = 5,
    document_id: uuid.UUID | None = None,
) -> list[SearchResult]:
    """Return the owner's chunks closest to the query, best first.

    Never commits or rolls back a transaction the caller already opened, and does
    not flush pending objects. A caller that has one open keeps its connection
    during the embedding call, so end it first where possible.
    """
    with observe("retrieval.semantic", as_type="retriever", candidate_k=top_k) as span:
        if not query.strip():
            raise ValueError("Query must not be empty.")

        try:
            # Check access before paying for an embedding.
            if document_id is not None:
                async with read_scope(db):
                    await documents.get_document(db, owner_id, document_id)

            vector = await provider.embed_query(query.strip())

            async with read_scope(db):
                found = await _nearest_chunks(
                    db, owner_id, vector, provider, top_k, document_id
                )
                span.update(retrieved_chunks=len(found))
                return found
        except SQLAlchemyError as error:
            # The full error includes query parameters, so log only its type.
            logger.error("Semantic search failed: %s", type(error).__name__)
            raise RetrievalError("Search is temporarily unavailable.") from error


async def _nearest_chunks(
    db: AsyncSession,
    owner_id: uuid.UUID,
    vector: list[float],
    provider: EmbeddingProvider,
    top_k: int,
    document_id: uuid.UUID | None,
) -> list[SearchResult]:
    # HNSW filters rows after the index scan, so other users' vectors could crowd
    # out ours. Iterative scans (pgvector 0.8+) keep scanning until top_k rows
    # pass the filters, in exact distance order. read_scope undoes SET LOCAL.
    await db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))

    distance = ChunkEmbedding.embedding.cosine_distance(vector).label("distance")
    statement = (
        select_current_chunks(owner_id, document_id, distance)
        .join(ChunkEmbedding, ChunkEmbedding.chunk_id == DocumentChunk.id)
        .where(
            # Vectors from different models are not comparable.
            ChunkEmbedding.provider == provider.name,
            ChunkEmbedding.model == provider.model,
        )
        .order_by(distance)
        .limit(top_k)
    )

    rows = (await db.execute(statement)).all()
    return [
        SearchResult(**chunk_fields(row), similarity=1.0 - row.distance) for row in rows
    ]


def select_current_chunks(
    owner_id: uuid.UUID, document_id: uuid.UUID | None, *extra_columns
) -> Select:
    """The chunks a user may search, shared by every retrieval method."""
    # Ignore chunks left over from older versions of a document.
    latest_version = (
        select(DocumentVersion.id)
        .where(DocumentVersion.document_id == Document.id)
        .order_by(DocumentVersion.version.desc())
        .limit(1)
        .correlate(Document)
        .scalar_subquery()
    )
    statement = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title,
            Document.filename,
            DocumentChunk.content,
            DocumentChunk.page_start,
            DocumentChunk.page_end,
            DocumentChunk.chunk_index,
            *extra_columns,
        )
        .select_from(DocumentChunk)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            Document.owner_id == owner_id,
            Document.status == "completed",
            DocumentChunk.document_version_id == latest_version,
            DocumentChunk.content.regexp_match(r"\S"),
        )
    )
    if document_id is not None:
        statement = statement.where(Document.id == document_id)
    return statement


def chunk_fields(row: Row) -> dict:
    """Source metadata common to all search results."""
    return {
        "chunk_id": row.id,
        "document_id": row.document_id,
        # The title is the uploaded file name without its extension.
        "document_name": row.title + Path(row.filename).suffix,
        "content": row.content,
        "page_number": row.page_start,
        "page_end": row.page_end,
        "chunk_index": row.chunk_index,
    }
