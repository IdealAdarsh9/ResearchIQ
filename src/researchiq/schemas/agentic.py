from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from researchiq.schemas.rag import RAGResponse
from researchiq.schemas.search import ContextSource, HybridSearchResult, Query

Strategy = Literal["semantic", "hybrid"]
Term = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]
Terms = Annotated[list[Term], Field(max_length=10)]
Missing = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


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


class ModelEvaluation(BaseModel):
    """What the evaluator LLM is allowed to say. Nothing else is read."""

    model_config = ConfigDict(extra="forbid", strict=True)

    relevance: float = Field(ge=0, le=1)
    coverage: float = Field(ge=0, le=1)
    sufficient: bool
    missing_information: Annotated[list[Missing], Field(max_length=10)]
    supporting_source_ids: Annotated[list[int], Field(max_length=50)]
    retry_likely_to_help: bool
    improved_query: Annotated[str, StringConstraints(max_length=2000)] | None


class Evaluation(ModelEvaluation):
    """A validated evaluation. `sufficient` is the server's decision."""

    # Codes explaining a negative decision.
    issues: list[str]


RetrievalStatus = Literal["sufficient", "insufficient", "no_results"]


class CorrectionMetadata(BaseModel):
    """How retrieval was judged and corrected. Evaluation is of the final attempt."""

    evaluation: Evaluation | None  # null when there were no passages to judge
    initial_strategy: Strategy
    final_strategy: Strategy
    retry_performed: bool
    retry_reason: str | None
    retrieval_attempts: int


class EvaluateRequest(BaseModel):
    query: Query
    document_id: UUID | None = None


class EvaluateResponse(CorrectionMetadata):
    query: str
    retrieval_query: str  # the query of the evaluated attempt
    verdict: RetrievalStatus
    analysis: QueryAnalysis | None
    plan: RetrievalPlan
    executed: ExecutedRetrieval
    sources: list[ContextSource]
    context_tokens: int
    context_chunks: int
    model: str


class AgenticResponse(RAGResponse, CorrectionMetadata):
    """`query` is the original question."""

    retrieval_query: str
    analysis: QueryAnalysis | None
    plan: RetrievalPlan
    executed: ExecutedRetrieval
    session_id: UUID | None = None
