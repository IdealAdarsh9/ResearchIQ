
import uuid
import logging
from pathlib import Path
from uuid import UUID

from sqlalchemy import select
from researchiq.models import Document, User

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.database.session import get_db

router = APIRouter()

STORAGE_DIR = Path("storage/documents")
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

logger = logging.getLogger(__name__)


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX, and TXT files are supported.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit.",
        )

    document_id = uuid.uuid4()
    stored_filename = f"{document_id}{extension}"

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    file_path = STORAGE_DIR / stored_filename

    try:
        file_path.write_bytes(content)

        # Get or create a development user
        result = await db.execute(
            select(User).where(User.email == "dev@researchiq.local")
        )
        owner = result.scalar_one_or_none()

        if owner is None:
            owner = User(
                email="dev@researchiq.local",
                full_name="Development User",
            )
            db.add(owner)
            await db.flush()

        # Create document associated with the user
        document = Document(
            id=document_id,
            owner_id=owner.id,
            title=Path(file.filename or "Untitled").stem,
            filename=stored_filename,
            status="pending",
        )

        db.add(document)
        await db.commit()
        await db.refresh(document)

    except Exception:
        logger.exception("Failed to save uploaded document")
        file_path.unlink(missing_ok=True)
        await db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Could not save the uploaded document.",
        )

    return {
        "message": "Document uploaded successfully.",
        "document_id": str(document.id),
        "filename": document.filename,
        "status": document.status,
    }


@router.get("/")
async def list_documents(
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Document).order_by(Document.created_at.desc())
    )
    documents = result.scalars().all()

    return [
        {
            "document_id": str(document.id),
            "title": document.title,
            "filename": document.filename,
            "status": document.status,
            "created_at": document.created_at,
        }
        for document in documents
    ]


@router.get("/{document_id}")
async def get_document(
    document_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    document = result.scalar_one_or_none()

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return {
        "document_id": str(document.id),
        "title": document.title,
        "filename": document.filename,
        "status": document.status,
        "created_at": document.created_at,
    }

