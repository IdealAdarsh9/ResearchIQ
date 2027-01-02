from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from researchiq.schemas.rag import RAGResponse
from researchiq.schemas.search import HybridSearchResult, Query

Strategy = Literal["semantic", "hybrid"]
Term = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
Terms = Annotated[list[Term], Field(max_length=10)]


class ModelAnalysis(BaseModel):
    """What the LLM is allowed to say about a question. Nothing else is read."""

    model_config = ConfigDict(extra="forbid", strict=True)

    intent: Literal[
        "factual", "summary", "comparison", "procedural", "exploratory", "other"
    ]
    complexity: Literal["simple", "moderate", "complex"]
    topics: Terms
    entities: Terms
    keywords: Terms
    semantic_useful: bool
    exact_match_important: bool
    multiple_requirements: bool


class QueryAnalysis(ModelAnalysis):
    is_follow_up: bool  # decided by the server, not the model


class RetrievalPlan(BaseModel):
    """A validated plan. It never contains a user or document chosen by a model."""

    model_config = ConfigDict(frozen=True)

    strategy: Strategy
    top_k: int = Field(ge=1, le=50)
    candidate_k: int = Field(ge=1, le=50)
    use_reranking: bool
    max_context_tokens: int = Field(ge=100, le=32_000)
    document_id: UUID | None = None


class ContextCandidate(HybridSearchResult):
    """A retrieved chunk; scores are null for steps that were not run."""

    rrf_score: float | None = None
    rerank_score: float | None = None


class ExecutedRetrieval(BaseModel):
    strategy: Strategy
    reranked: bool
    # Short codes naming every safe default that was applied.
    fallbacks: list[str]


class AgenticRequest(BaseModel):
    query: Query
    document_id: UUID | None = None
    # Continue (and save to) one of your chat sessions.
    session_id: UUID | None = None


class AgenticResponse(RAGResponse):
    """`query` is the original question."""

    retrieval_query: str
    analysis: QueryAnalysis | None
    plan: RetrievalPlan
    executed: ExecutedRetrieval
    session_id: UUID | None = None
