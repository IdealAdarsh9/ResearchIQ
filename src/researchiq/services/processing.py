import asyncio
import logging
import uuid

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.models import Document, DocumentVersion
from researchiq.services import documents, storage
from researchiq.services.exceptions import ExtractionError, ProcessingConflictError
from researchiq.services.text_extraction import extract_pages

logger = logging.getLogger(__name__)


async def process_document(
    db: AsyncSession, owner_id: uuid.UUID, document_id: uuid.UUID
) -> Document:
    document = await documents.get_document(db, owner_id, document_id)

    # Atomic claim: only one request can move a document into "processing".
    claimed = await db.scalar(
        update(Document)
        .where(Document.id == document_id, Document.status.in_(["pending", "failed"]))
        .values(status="processing", error_message=None)
        .returning(Document.id)
    )
    await db.commit()
    if claimed is None:
        raise ProcessingConflictError("Document is already processing or completed.")

    try:
        path = storage.path_for(document.filename)
        # Parsing is blocking and CPU-bound, so keep it off the event loop.
        pages = await asyncio.to_thread(extract_pages, path)

        version = await documents.get_latest_version(db, document_id)
        if version is None:  # documents uploaded before versions were recorded
            file_hash = await asyncio.to_thread(storage.hash_file, path)
            version = DocumentVersion(
                document_id=document_id, version=1, file_hash=file_hash
            )
            db.add(version)
        version.pages = pages
        document.status = "completed"
        document.error_message = None
        await db.commit()
    except ExtractionError as error:
        await _mark_failed(db, document_id, str(error))
    except Exception:
        logger.exception("Processing failed for document %s", document_id)
        await _mark_failed(db, document_id, "Processing failed unexpectedly.")

    await db.refresh(document)
    return document


async def _mark_failed(db: AsyncSession, document_id: uuid.UUID, message: str) -> None:
    await db.rollback()
    await db.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(status="failed", error_message=message)
    )
    await db.commit()
