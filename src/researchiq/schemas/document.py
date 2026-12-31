from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: UUID = Field(validation_alias="id")
    title: str
    filename: str
    status: str
    error_message: str | None
    created_at: datetime


class UploadResponse(BaseModel):
    message: str
    document_id: UUID
    filename: str
    status: str


class PageRead(BaseModel):
    page: int | None
    text: str


class DocumentText(BaseModel):
    document_id: UUID
    version: int
    pages: list[PageRead]


class ChunkResult(BaseModel):
    document_id: UUID
    version: int
    chunk_count: int
    created: bool


class ChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    chunk_index: int
    content: str
    token_count: int
    page_start: int | None
    page_end: int | None
    metadata: dict = Field(validation_alias="chunk_metadata")


class ChunkList(BaseModel):
    document_id: UUID
    version: int | None
    document_version_id: UUID | None
    total: int
    chunks: list[ChunkRead]
