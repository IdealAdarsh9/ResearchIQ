from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from researchiq.api.deps import CurrentUser, DbSession
from researchiq.schemas.document import DocumentRead, DocumentText, UploadResponse
from researchiq.services import documents, processing

router = APIRouter()


@router.post(
    "/upload", status_code=status.HTTP_201_CREATED, response_model=UploadResponse
)
async def upload_document(
    db: DbSession, user: CurrentUser, file: Annotated[UploadFile, File()]
):
    document = await documents.create_document(db, user.id, file)
    return UploadResponse(
        message="Document uploaded successfully.",
        document_id=document.id,
        filename=document.filename,
        status=document.status,
    )


@router.get("/", response_model=list[DocumentRead])
async def list_documents(db: DbSession, user: CurrentUser):
    return await documents.list_documents(db, user.id)


@router.get("/{document_id}", response_model=DocumentRead)
async def get_document(document_id: UUID, db: DbSession, user: CurrentUser):
    return await documents.get_document(db, user.id, document_id)


@router.post("/{document_id}/process", response_model=DocumentRead)
async def process_document(document_id: UUID, db: DbSession, user: CurrentUser):
    return await processing.process_document(db, user.id, document_id)


@router.get("/{document_id}/text", response_model=DocumentText)
async def get_document_text(document_id: UUID, db: DbSession, user: CurrentUser):
    await documents.get_document(db, user.id, document_id)  # ownership check
    version = await documents.get_latest_version(db, document_id)
    if version is None or version.pages is None:
        raise HTTPException(status_code=409, detail="Document is not processed yet.")
    return DocumentText(
        document_id=document_id, version=version.version, pages=version.pages
    )
