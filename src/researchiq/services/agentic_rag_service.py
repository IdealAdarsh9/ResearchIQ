"""Analyse, plan, retrieve, evaluate, retry at most a bounded number of times."""

import asyncio
import logging
import uuid
from dataclasses import dataclass

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.config import settings
from researchiq.core.observability import current_span, observe
from researchiq.schemas.agentic import (
    AgenticRequest,
    AgenticResponse,
    ContextCandidate,
    EvaluateRequest,
    EvaluateResponse,
    Evaluation,
    ExecutedRetrieval,
    QueryAnalysis,
    RetrievalPlan,
    RetrievalStatus,
    Strategy,
)
from researchiq.schemas.rag import RAGResponse
from researchiq.schemas.search import AssembledContext, HybridSearchResult
from researchiq.services import (
    chat_service,
    documents,
    hybrid_search_service,
    rag_service,
    reranking_service,
    retrieval_service,
)
from researchiq.services.context_assembly_service import assemble_context
from researchiq.services.conversation_history import Turn, standalone_query
from researchiq.services.embedding_provider import EmbeddingProvider
from researchiq.services.exceptions import (
    EmbeddingProviderError,
    EvaluationError,
    LLMProviderError,
    RerankerProviderError,
    RetrievalError,
)
from researchiq.services.llm_service import GroqLLMService
from researchiq.services.query_analysis_service import analyze_query
from researchiq.services.reranker_provider import RerankerProvider
from researchiq.services.retrieval_evaluation_service import evaluate_context
from researchiq.services.retrieval_planner_service import plan_retrieval
from researchiq.services.retry_planner_service import plan_retry

logger = logging.getLogger(__name__)

RETRY_FAILURES = (
    EmbeddingProviderError,
    EvaluationError,
    LLMProviderError,
    RetrievalError,
)


async def _check_document(
    db: AsyncSession, owner_id: uuid.UUID, document_id: uuid.UUID
) -> None:
    """Reject an unknown or foreign document before any provider call."""
    try:
        async with retrieval_service.read_scope(db):
            await documents.get_document(db, owner_id, document_id)
    except SQLAlchemyError as error:
        logger.error("Document check failed: %s", type(error).__name__)
        raise RetrievalError("Search is temporarily unavailable.") from error


async def _retrieve(
    db: AsyncSession,
    owner_id: uuid.UUID,
    query: str,
    plan: RetrievalPlan,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider | None,
    fallbacks: list[str],
    *,
    carried: list[ContextCandidate] | None = None,
    rank_query: str | None = None,
) -> tuple[list[ContextCandidate], bool]:
    """Run the planned search. Returns candidates and whether they were reranked.

    `carried` passages are kept ahead of new ones. Reranking judges the combined
    set against `rank_query` (the user's need, not a rewritten search string).
    """
    if plan.strategy == "semantic":
        found = await retrieval_service.semantic_search(
            db,
            owner_id,
            query,
            embedding_provider,
            plan.candidate_k,
            plan.document_id,
        )
        candidates = [
            ContextCandidate(
                **r.model_dump(exclude={"similarity"}),
                semantic_rank=i,
                keyword_rank=None,
            )
            for i, r in enumerate(found, start=1)
        ]
    else:
        found = await hybrid_search_service.hybrid_search(
            db,
            owner_id,
            query,
            embedding_provider,
            plan.candidate_k,
            plan.document_id,
        )
        candidates = [ContextCandidate(**r.model_dump()) for r in found]

    if carried:
        kept = {c.chunk_id for c in carried}
        candidates = [
            *(c.model_copy(update={"rerank_score": None}) for c in carried),
            *(c for c in candidates if c.chunk_id not in kept),
        ]

    if not (plan.use_reranking and reranker and candidates):
        return candidates, False

    # The reranker only reads content; its input schema needs a numeric rrf_score.
    by_id = {c.chunk_id: c for c in candidates}
    inputs = [
        HybridSearchResult(
            **c.model_dump(exclude={"rrf_score", "rerank_score"}),
            rrf_score=c.rrf_score or 0.0,
        )
        for c in candidates
    ]
    try:
        ranked = await reranking_service.rerank(
            rank_query or query, inputs, reranker, len(inputs)
        )
    except RerankerProviderError:
        fallbacks.append("reranking_failed")
        return candidates, False
    return [
        by_id[r.chunk_id].model_copy(update={"rerank_score": r.rerank_score})
        for r in ranked
    ], True


@dataclass
class _Attempt:
    query: str
    plan: RetrievalPlan
    candidates: list[ContextCandidate]
    context: AssembledContext
    evaluation: Evaluation | None
    reranked: bool

    @property
    def verdict(self) -> RetrievalStatus:
        if not self.context.sources and not self.context.omitted.over_budget:
            return "no_results"
        if self.evaluation and self.evaluation.sufficient:
            return "sufficient"
        return "insufficient"


@dataclass
class _Outcome:
    analysis: QueryAnalysis | None
    attempt: _Attempt  # the attempt whose evidence counts
    initial_strategy: Strategy
    attempts: int
    retry_reason: str | None
    fallbacks: list[str]

    def metadata(self) -> dict:
        final = self.attempt
        return {
            "analysis": self.analysis,
            "plan": final.plan,
            "executed": ExecutedRetrieval(
                strategy=final.plan.strategy,
                reranked=final.reranked,
                fallbacks=self.fallbacks,
            ),
            "retrieval_query": final.query,
            "evaluation": final.evaluation,
            "initial_strategy": self.initial_strategy,
            "final_strategy": final.plan.strategy,
            "retry_performed": self.attempts > 1,
            "retry_reason": self.retry_reason,
            "retrieval_attempts": self.attempts,
        }


async def _gather_evidence(
    db: AsyncSession,
    owner_id: uuid.UUID,
    question: str,
    need: str,
    analysis: QueryAnalysis | None,
    document_id: uuid.UUID | None,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider | None,
    llm: GroqLLMService,
) -> _Outcome:
    """Retrieve and evaluate, retrying at most max_retrieval_retries times.

    `need` is the standalone question every attempt is judged against, so that a
    rewritten search string can never change what counts as an answer.
    """
    plan, fallbacks = plan_retrieval(
        analysis,
        document_id=document_id,
        reranker_available=reranker is not None,
    )

    async def attempt(
        query: str, plan: RetrievalPlan, carried: list[ContextCandidate]
    ) -> _Attempt:
        candidates, reranked = await _retrieve(
            db,
            owner_id,
            query,
            plan,
            embedding_provider,
            reranker,
            fallbacks,
            carried=carried,
            rank_query=need,
        )
        context = await asyncio.to_thread(
            assemble_context,
            question,
            candidates,
            max_tokens=plan.max_context_tokens,
            max_chunks=plan.top_k,
        )
        evaluation = None
        if context.sources:
            evaluation = await evaluate_context(need, context, llm)
        return _Attempt(query, plan, candidates, context, evaluation, reranked)

    current = await attempt(need, plan, [])
    attempts, reason = 1, None
    for _ in range(settings.max_retrieval_retries):
        if current.verdict == "sufficient":
            break
        retry = plan_retry(
            current.query,
            current.plan,
            current.context,
            current.evaluation,
            reranker_available=reranker is not None,
        )
        if retry is None:
            break
        attempts, reason = attempts + 1, retry.reason
        supporting = set(
            current.evaluation.supporting_source_ids if current.evaluation else []
        )
        useful = {
            s.chunk_id for s in current.context.sources if s.source_id in supporting
        }
        carried = [c for c in current.candidates if c.chunk_id in useful]
        try:
            with observe(
                "self_correction_retry",
                attempt=attempts,
                reason=reason,
                strategy=retry.plan.strategy,
            ):
                corrected = await attempt(retry.query, retry.plan, carried)
            if current.context.sources and not corrected.context.sources:
                break  # keep the passages that were found, not an empty retry
            current = corrected
        except RETRY_FAILURES as error:
            # The earlier evidence was insufficient, so this stays unanswered.
            logger.warning("Retrieval retry failed: %s", type(error).__name__)
            fallbacks.append("retry_failed")
            break

    return _Outcome(analysis, current, plan.strategy, attempts, reason, fallbacks)


def _log(outcome: _Outcome) -> None:
    """Metadata only: no question, passage or answer text."""
    final = outcome.attempt
    current_span().update(
        initial_strategy=outcome.initial_strategy,
        final_strategy=final.plan.strategy,
        retrieval_attempts=outcome.attempts,
        verdict=final.verdict,
        context_chunks=final.context.total_chunks,
        context_tokens=final.context.total_tokens,
        retry_reason=outcome.retry_reason,
        fallbacks=outcome.fallbacks,
    )
    logger.info(
        "agentic strategy=%s->%s attempts=%d verdict=%s chunks=%d reason=%s "
        "fallbacks=%s",
        outcome.initial_strategy,
        final.plan.strategy,
        outcome.attempts,
        final.verdict,
        final.context.total_chunks,
        outcome.retry_reason,
        ",".join(outcome.fallbacks) or "none",
    )


async def ask(
    db: AsyncSession,
    owner_id: uuid.UUID,
    request: AgenticRequest,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider | None,
    llm: GroqLLMService,
) -> AgenticResponse:
    """Answer only from evidence judged sufficient, optionally as a chat turn.

    LLM calls: one rewrite (follow-ups), one analysis, one evaluation per attempt
    and at most one answer.
    """
    if request.document_id is not None:
        await _check_document(db, owner_id, request.document_id)
    details: dict = {}

    async def produce(history: list[Turn]) -> RAGResponse:
        original = request.query
        need = await standalone_query(history, original, llm)
        follow_up = need != original
        analysis = await analyze_query(need, llm, is_follow_up=follow_up)
        # The model answers the user's own words; for a follow-up it also needs
        # to know what they refer to.
        question = original
        if follow_up:
            question = f"{original}\n(Standalone meaning: {need})"
        outcome = await _gather_evidence(
            db,
            owner_id,
            question,
            need,
            analysis,
            request.document_id,
            embedding_provider,
            reranker,
            llm,
        )
        context = outcome.attempt.context
        if outcome.attempt.verdict == "insufficient" and context.sources:
            answer = rag_service.insufficient_evidence(context, llm.model)
        else:
            # Sufficient evidence, or nothing to send (no LLM call is made then).
            answer = await rag_service.generate_answer(context, llm)
        answer = answer.model_copy(update={"query": original})
        details.update(outcome.metadata())
        _log(outcome)
        return answer

    if request.session_id is None:
        answer = await produce([])
    else:
        turn = await chat_service.run_turn(
            db, owner_id, request.session_id, request.query, produce
        )
        answer = turn.rag
    return AgenticResponse(
        **answer.model_dump(), **details, session_id=request.session_id
    )


async def evaluate(
    db: AsyncSession,
    owner_id: uuid.UUID,
    request: EvaluateRequest,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider | None,
    llm: GroqLLMService,
) -> EvaluateResponse:
    """The same pipeline as `ask`, stopping before answer generation."""
    if request.document_id is not None:
        await _check_document(db, owner_id, request.document_id)
    analysis = await analyze_query(request.query, llm)
    outcome = await _gather_evidence(
        db,
        owner_id,
        request.query,
        request.query,
        analysis,
        request.document_id,
        embedding_provider,
        reranker,
        llm,
    )
    _log(outcome)
    context = outcome.attempt.context
    return EvaluateResponse(
        **outcome.metadata(),
        query=request.query,
        verdict=outcome.attempt.verdict,
        sources=context.sources,
        context_tokens=context.total_tokens,
        context_chunks=context.total_chunks,
        model=llm.model,
    )
