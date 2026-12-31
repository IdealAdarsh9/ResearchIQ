"""Embeds a document's chunks and reports progress."""

import asyncio
import logging
import uuid
from weakref import WeakValueDictionary

from sqlalchemy import and_, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.config import settings
from researchiq.models import ChunkEmbedding, DocumentChunk
from researchiq.schemas.embedding import EmbeddingRunResult, EmbeddingStatus
from researchiq.services import documents
from researchiq.services.embedding_provider import EmbeddingProvider
from researchiq.services.exceptions import (
    DocumentNotReadyError,
    EmbeddingProviderError,
)

logger = logging.getLogger(__name__)

# Stops simultaneous requests in this process from paying for the same chunks.
_locks: WeakValueDictionary[uuid.UUID, asyncio.Lock] = WeakValueDictionary()


async def embed_document(
    db: AsyncSession,
    owner_id: uuid.UUID,
    document_id: uuid.UUID,
    provider: EmbeddingProvider,
) -> EmbeddingRunResult:
    document = await documents.get_document(db, owner_id, document_id)
    if document.status != "completed":
        raise DocumentNotReadyError("Process the document before embedding it.")

    lock = _locks.setdefault(document_id, asyncio.Lock())
    async with lock:
        return await _embed_missing(db, document_id, document.title, provider)


async def _embed_missing(
    db: AsyncSession,
    document_id: uuid.UUID,
    title: str,
    provider: EmbeddingProvider,
) -> EmbeddingRunResult:
    version = await documents.get_latest_version(db, document_id)
    rows = []
    if version is not None:
        result = await db.execute(
            select(DocumentChunk.id, DocumentChunk.content, ChunkEmbedding.id)
            .outerjoin(
                ChunkEmbedding,
                and_(
                    ChunkEmbedding.chunk_id == DocumentChunk.id,
                    ChunkEmbedding.provider == provider.name,
                    ChunkEmbedding.model == provider.model,
                ),
            )
            .where(DocumentChunk.document_version_id == version.id)
            .order_by(DocumentChunk.chunk_index)
        )
        rows = result.all()
    if not rows:
        raise DocumentNotReadyError("Chunk the document before embedding it.")
    await db.commit()  # do not hold a transaction open during API calls

    missing = [(chunk_id, text) for chunk_id, text, done in rows if done is None]
    pending = [(chunk_id, text) for chunk_id, text in missing if text.strip()]
    skipped = len(rows) - len(missing)
    failed = len(missing) - len(pending)  # empty chunks are never sent
    created = 0
    error: EmbeddingProviderError | None = None

    size = settings.embedding_batch_size
    for start in range(0, len(pending), size):
        batch = pending[start : start + size]
        try:
            vectors = await provider.embed_documents([(title, t) for _, t in batch])
        except EmbeddingProviderError as exc:
            # Stop: later batches would most likely fail too.
            error = exc
            failed += len(pending) - start
            break
        inserted = await db.scalars(
            insert(ChunkEmbedding)
            .values(
                [
                    {
                        "chunk_id": chunk_id,
                        "provider": provider.name,
                        "model": provider.model,
                        "dimensions": provider.dimensions,
                        "embedding": vector,
                    }
                    for (chunk_id, _), vector in zip(batch, vectors, strict=True)
                ]
            )
            .on_conflict_do_nothing(constraint="uq_chunk_embeddings_chunk_model")
            .returning(ChunkEmbedding.id)
        )
        count = len(inserted.all())
        # Commit per batch so a later failure never discards paid-for work.
        await db.commit()
        created += count
        skipped += len(batch) - count

    logger.info(
        "Embedded document %s with %s: created=%d skipped=%d failed=%d",
        document_id,
        provider.model,
        created,
        skipped,
        failed,
    )
    if error is not None and created == 0:
        raise error
    return EmbeddingRunResult(
        document_id=document_id,
        provider=provider.name,
        model=provider.model,
        dimensions=provider.dimensions,
        created=created,
        skipped=skipped,
        failed=failed,
        error=str(error) if error else None,
    )


async def get_status(
    db: AsyncSession, owner_id: uuid.UUID, document_id: uuid.UUID
) -> EmbeddingStatus:
    """Progress for the configured model on the latest document version."""
    await documents.get_document(db, owner_id, document_id)
    version = await documents.get_latest_version(db, document_id)

    total = embedded = 0
    last_embedded_at = None
    if version is not None:
        row = (
            await db.execute(
                select(
                    func.count(DocumentChunk.id),
                    func.count(ChunkEmbedding.id),
                    func.max(ChunkEmbedding.created_at),
                )
                .outerjoin(
                    ChunkEmbedding,
                    and_(
                        ChunkEmbedding.chunk_id == DocumentChunk.id,
                        ChunkEmbedding.provider == settings.embedding_provider,
                        ChunkEmbedding.model == settings.embedding_model,
                    ),
                )
                .where(DocumentChunk.document_version_id == version.id)
            )
        ).one()
        total, embedded, last_embedded_at = row

    if embedded == 0:
        state = "not_started"
    elif embedded < total:
        state = "partial"
    else:
        state = "completed"
    return EmbeddingStatus(
        document_id=document_id,
        version=version.version if version else None,
        provider=settings.embedding_provider,
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        status=state,
        total_chunks=total,
        embedded_chunks=embedded,
        pending_chunks=total - embedded,
        last_embedded_at=last_embedded_at,
    )
