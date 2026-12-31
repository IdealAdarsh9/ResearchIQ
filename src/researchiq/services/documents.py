import uuid
from pathlib import Path

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.models import Document, DocumentVersion
from researchiq.services import storage
from researchiq.services.exceptions import DocumentNotFoundError, InvalidUploadError

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


async def create_document(
    db: AsyncSession, owner_id: uuid.UUID, upload: UploadFile
) -> Document:
    original = Path(upload.filename or "")
    extension = original.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise InvalidUploadError("Only PDF, DOCX, and TXT files are supported.")

    document_id = uuid.uuid4()
    filename = f"{document_id}{extension}"
    stored = await storage.save_upload(upload, filename)

    document = Document(
        id=document_id,
        owner_id=owner_id,
        title=(original.stem or "Untitled")[:500],
        filename=filename,
        status="pending",
        versions=[DocumentVersion(version=1, file_hash=stored.sha256)],
    )
    try:
        db.add(document)
        await db.commit()
    except Exception:
        await db.rollback()
        stored.path.unlink(missing_ok=True)
        raise
    return document


async def list_documents(db: AsyncSession, owner_id: uuid.UUID) -> list[Document]:
    result = await db.scalars(
        select(Document)
        .where(Document.owner_id == owner_id)
        .order_by(Document.created_at.desc())
    )
    return list(result)


async def get_document(
    db: AsyncSession, owner_id: uuid.UUID, document_id: uuid.UUID
) -> Document:
    document = await db.scalar(
        select(Document).where(
            Document.id == document_id, Document.owner_id == owner_id
        )
    )
    if document is None:
        raise DocumentNotFoundError("Document not found.")
    return document


async def get_latest_version(
    db: AsyncSession, document_id: uuid.UUID, for_update: bool = False
) -> DocumentVersion | None:
    query = (
        select(DocumentVersion)
        .where(DocumentVersion.document_id == document_id)
        .order_by(DocumentVersion.version.desc())
        .limit(1)
    )
    if for_update:
        query = query.with_for_update()
    return await db.scalar(query)
