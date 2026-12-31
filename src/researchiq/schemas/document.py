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
