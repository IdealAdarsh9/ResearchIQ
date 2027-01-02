"""Turns a query analysis into a retrieval plan with fixed, testable rules.

There is deliberately no LLM here: the model describes the question, and this code
decides what to run, within server limits.
"""

import logging
import uuid

from pydantic import ValidationError

from researchiq.core.config import settings
from researchiq.core.observability import current_span, observe
from researchiq.schemas.agentic import QueryAnalysis, RetrievalPlan, Strategy

logger = logging.getLogger(__name__)

# complexity: (top_k, candidate_k, share of the default context budget)
SIZES = {
    "simple": (4, 15, 0.75),
    "moderate": (6, 25, 1.0),
    "complex": (10, 40, 1.0),
}


def _make_plan(
    strategy: Strategy,
    size: str,
    rerank: bool,
    document_id: uuid.UUID | None,
) -> RetrievalPlan:
    top_k, candidate_k, share = SIZES[size]
    top_k = min(top_k, settings.context_max_chunks)
    budget = int(settings.agentic_default_context_tokens * share)
    return RetrievalPlan(
        strategy=strategy,
        top_k=top_k,
        candidate_k=max(top_k, min(candidate_k, settings.agentic_max_candidates)),
        use_reranking=rerank,
        max_context_tokens=max(100, min(budget, settings.context_max_tokens)),
        document_id=document_id,
    )


def _choose(analysis: QueryAnalysis) -> tuple[Strategy, str, bool]:
    size = analysis.complexity
    if analysis.multiple_requirements or analysis.intent == "comparison":
        size = "complex"
    conceptual = (
        analysis.semantic_useful
        and not analysis.exact_match_important
        and not analysis.multiple_requirements
    )
    strategy: Strategy = "semantic" if conceptual else "hybrid"
    # A simple conceptual question does not justify a reranking call.
    rerank = not (conceptual and size == "simple")
    return strategy, size, rerank


def plan_retrieval(
    analysis: QueryAnalysis | None,
    *,
    document_id: uuid.UUID | None = None,
    reranker_available: bool = True,
) -> tuple[RetrievalPlan, list[str]]:
    """Return the plan and the codes of any fallbacks applied.

    document_id comes only from the caller's request.
    """
    with observe("retrieval_planning"):
        fallbacks: list[str] = []
        default = (settings.agentic_default_strategy, "moderate", True)
        if analysis is None:
            fallbacks.append("analysis_unavailable")
        try:
            strategy, size, rerank = _choose(analysis) if analysis else default
            plan = _make_plan(strategy, size, rerank, document_id)
        except (ValidationError, KeyError, ValueError) as error:
            logger.warning("Invalid retrieval plan: %s", type(error).__name__)
            fallbacks.append("invalid_plan")
            plan = _make_plan(default[0], default[1], default[2], document_id)

        if plan.use_reranking and not reranker_available:
            fallbacks.append("reranker_not_configured")
            plan = plan.model_copy(update={"use_reranking": False})
        current_span().update(
            strategy=plan.strategy,
            top_k=plan.top_k,
            candidate_k=plan.candidate_k,
            use_reranking=plan.use_reranking,
            max_context_tokens=plan.max_context_tokens,
            fallbacks=fallbacks,
        )
        return plan, fallbacks
