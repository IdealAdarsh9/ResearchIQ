from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from researchiq.api.deps import CurrentUser, DbSession
from researchiq.schemas.document import (
    ChunkList,
    ChunkResult,
    DocumentRead,
    DocumentText,
    UploadResponse,
)
from researchiq.schemas.embedding import EmbeddingRunResult, EmbeddingStatus
from researchiq.services import (
    chunking_service,
    documents,
    embedding_service,
    processing,
)
from researchiq.services.embedding_provider import (
    EmbeddingProvider,
    get_embedding_provider,
)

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


@router.post("/{document_id}/chunk", response_model=ChunkResult)
async def chunk_document(document_id: UUID, db: DbSession, user: CurrentUser):
    version, count, created = await chunking_service.chunk_document(
        db, user.id, document_id
    )
    return ChunkResult(
        document_id=document_id,
        version=version.version,
        chunk_count=count,
        created=created,
    )


@router.get("/{document_id}/chunks", response_model=ChunkList)
async def get_document_chunks(
    document_id: UUID,
    db: DbSession,
    user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    version, total, chunks = await chunking_service.list_chunks(
        db, user.id, document_id, limit, offset
    )
    return ChunkList(
        document_id=document_id,
        version=version.version if version else None,
        document_version_id=version.id if version else None,
        total=total,
        chunks=chunks,
    )


@router.post("/{document_id}/embed", response_model=EmbeddingRunResult)
async def embed_document(
    document_id: UUID,
    db: DbSession,
    user: CurrentUser,
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
):
    return await embedding_service.embed_document(db, user.id, document_id, provider)


@router.get("/{document_id}/embeddings", response_model=EmbeddingStatus)
async def get_embedding_status(document_id: UUID, db: DbSession, user: CurrentUser):
    return await embedding_service.get_status(db, user.id, document_id)
