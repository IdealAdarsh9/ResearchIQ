from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

Query = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class SemanticSearchRequest(BaseModel):
    query: Query
    top_k: int = Field(default=5, ge=1, le=50)
    document_id: UUID | None = None


class SearchResult(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_name: str
    content: str
    # Cosine similarity (1 - cosine distance): -1 to 1, higher is closer.
    similarity: float
    # First and last source page; null for DOCX and TXT.
    page_number: int | None
    page_end: int | None
    chunk_index: int


class SemanticSearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total: int
