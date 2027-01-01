from typing import Literal
from uuid import UUID

from pydantic import BaseModel

from researchiq.schemas.search import ContextRequest, ContextSource


class RAGRequest(ContextRequest):
    """Same fields and validation as a context request."""


class Citation(BaseModel):
    source_id: int  # matches "[Source N]" in the answer
    chunk_id: UUID
    document_id: UUID
    document_name: str
    page_number: int | None
    page_end: int | None


class RAGResponse(BaseModel):
    query: str
    answer: str
    status: Literal["answered", "insufficient_context", "no_results"]
    # Only the sources the answer cites; `sources` lists all the model was given.
    citations: list[Citation]
    sources: list[ContextSource]
    context_tokens: int
    context_chunks: int
    model: str
    truncated: bool = False
