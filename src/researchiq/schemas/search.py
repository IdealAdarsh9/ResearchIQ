from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints, model_validator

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
