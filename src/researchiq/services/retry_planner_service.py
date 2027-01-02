"""Decides whether and how to search once more. Fixed rules, no LLM call."""

from dataclasses import dataclass

from researchiq.core.config import settings
from researchiq.schemas.agentic import Evaluation, RetrievalPlan
from researchiq.schemas.search import AssembledContext

MAX_QUERY_CHARS = 2000


@dataclass(frozen=True)
class Retry:
    query: str
    plan: RetrievalPlan
    reason: str


def _better_query(query: str, evaluation: Evaluation) -> str:
    suggested = " ".join((evaluation.improved_query or "").split())
    if suggested and suggested.casefold() != query.casefold():
        return suggested[:MAX_QUERY_CHARS]
    missing = " ".join(evaluation.missing_information)
    return f"{query} {missing}".strip()[:MAX_QUERY_CHARS]


def _wider(plan: RetrievalPlan, strategy: str, rerank: bool) -> RetrievalPlan:
    """A larger plan within server limits. Ownership and filters are unchanged."""
    candidates = min(
        max(plan.candidate_k * 2, plan.candidate_k + 10),
        settings.agentic_max_candidates,
    )
    top_k = min(plan.top_k + 4, settings.context_max_chunks)
    return RetrievalPlan(
        strategy=strategy,
        top_k=top_k,
        candidate_k=max(top_k, candidates),
        use_reranking=rerank,
        max_context_tokens=settings.context_max_tokens,
        document_id=plan.document_id,
    )


def plan_retry(
    query: str,
    plan: RetrievalPlan,
    context: AssembledContext,
    evaluation: Evaluation | None,
    *,
    reranker_available: bool = True,
) -> Retry | None:
    """Return None when searching again is not worthwhile.

    A retry always reranks if it can: the cheap first attempt was not enough.
    """
    if not context.sources:
        # Passages that did not fit can be retried with a bigger budget. Nothing
        # retrieved at all means nothing is indexed for this search.
        bigger = plan.max_context_tokens < settings.context_max_tokens
        if context.omitted.over_budget and bigger:
            wider = _wider(plan, plan.strategy, reranker_available)
            return Retry(query, wider, "over_budget")
        return None
    if evaluation is None or evaluation.sufficient:
        return None
    if not evaluation.retry_likely_to_help:
        return None

    new_query = _better_query(query, evaluation)
    strategy = plan.strategy
    if strategy == "semantic":
        strategy = "hybrid"  # add exact-word matching
    elif new_query == query and evaluation.relevance < settings.min_relevance_score:
        strategy = "semantic"  # the words misled; try meaning alone

    wider = _wider(plan, strategy, reranker_available)
    if new_query == query and wider == plan:
        return None  # it would repeat the same search
    return Retry(new_query, wider, evaluation.issues[0])
