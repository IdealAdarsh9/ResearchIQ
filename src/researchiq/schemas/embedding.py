from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class EmbeddingRunResult(BaseModel):
    document_id: UUID
    provider: str
    model: str
    dimensions: int
    created: int
    skipped: int
    failed: int
    error: str | None = None


class EmbeddingStatus(BaseModel):
    document_id: UUID
    version: int | None
    provider: str
    model: str
    dimensions: int
    status: Literal["not_started", "partial", "completed"]
    total_chunks: int
    embedded_chunks: int
    pending_chunks: int
    last_embedded_at: datetime | None
