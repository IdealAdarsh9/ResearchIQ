from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints, model_validator

from researchiq.core.config import settings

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


class HybridSearchRequest(SemanticSearchRequest):
    pass


class HybridSearchResult(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_name: str
    content: str
    # Reciprocal Rank Fusion score. Only useful for ordering; not a similarity.
    rrf_score: float
    # Position in each method's ranking (from 1), or null if it was not returned.
    semantic_rank: int | None
    keyword_rank: int | None
    page_number: int | None
    page_end: int | None
    chunk_index: int


class HybridSearchResponse(BaseModel):
    query: str
    results: list[HybridSearchResult]
    total: int


DEFAULT_CANDIDATE_K = 20


class RerankedSearchRequest(SemanticSearchRequest):
    # Hybrid results to rerank. Defaults to 20, or top_k if that is larger.
    candidate_k: int | None = Field(default=None, ge=1, le=50)

    @model_validator(mode="after")
    def check_candidate_k(self) -> "RerankedSearchRequest":
        if self.candidate_k is None:
            self.candidate_k = max(DEFAULT_CANDIDATE_K, self.top_k)
        elif self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")
        return self


class RerankedSearchResult(HybridSearchResult):
    # Cross-encoder relevance from the reranking provider, 0 to 1.
    rerank_score: float


class RerankedSearchResponse(BaseModel):
    query: str
    results: list[RerankedSearchResult]
    total: int


ContextOrdering = Literal["relevance", "document"]


class ContextRequest(RerankedSearchRequest):
    # Both default to the server settings.
    max_context_tokens: int | None = Field(default=None, ge=100)
    ordering: ContextOrdering | None = None

    @model_validator(mode="after")
    def check_budget(self) -> "ContextRequest":
        if (self.max_context_tokens or 0) > settings.context_max_tokens:
            raise ValueError(
                f"max_context_tokens cannot exceed {settings.context_max_tokens}"
            )
        return self


class ContextSource(BaseModel):
    source_id: int  # matches "[Source N: ...]" in the context
    chunk_id: UUID
    document_id: UUID
    document_name: str
    page_number: int | None
    page_end: int | None
    chunk_index: int
    # Null when the step that produces a score was not run (agentic plans).
    rerank_score: float | None
    rrf_score: float | None
    semantic_rank: int | None
    keyword_rank: int | None


class OmittedChunks(BaseModel):
    duplicates: int = 0
    over_budget: int = 0


class AssembledContext(BaseModel):
    query: str
    context: str
    sources: list[ContextSource]
    total_chunks: int
    total_tokens: int
    max_tokens: int
    ordering: ContextOrdering
    omitted: OmittedChunks
