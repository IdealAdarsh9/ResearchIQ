"""Analyse, plan once, execute with the existing services, answer once. No loop."""

import asyncio
import logging
import uuid

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.schemas.agentic import (
    AgenticRequest,
    AgenticResponse,
    ContextCandidate,
    ExecutedRetrieval,
    RetrievalPlan,
)
from researchiq.schemas.rag import RAGResponse
from researchiq.schemas.search import HybridSearchResult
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
from researchiq.services.exceptions import RerankerProviderError, RetrievalError
from researchiq.services.llm_service import GroqLLMService
from researchiq.services.query_analysis_service import analyze_query
from researchiq.services.reranker_provider import RerankerProvider
from researchiq.services.retrieval_planner_service import plan_retrieval

logger = logging.getLogger(__name__)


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
) -> tuple[list[ContextCandidate], bool]:
    """Run the planned search. Returns candidates and whether they were reranked."""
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
        ranked = await reranking_service.rerank(query, inputs, reranker, len(inputs))
    except RerankerProviderError:
        fallbacks.append("reranking_failed")
        return candidates, False
    return [
        by_id[r.chunk_id].model_copy(update={"rerank_score": r.rerank_score})
        for r in ranked
    ], True


async def ask(
    db: AsyncSession,
    owner_id: uuid.UUID,
    request: AgenticRequest,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider | None,
    llm: GroqLLMService,
) -> AgenticResponse:
    """Answer one question, optionally as a saved turn of a chat session.

    At most three LLM calls: follow-up rewrite, analysis and answer.
    """
    if request.document_id is not None:
        await _check_document(db, owner_id, request.document_id)
    details: dict = {}

    async def produce(history: list[Turn]) -> RAGResponse:
        original = request.query
        query = await standalone_query(history, original, llm)
        follow_up = query != original
        analysis = await analyze_query(query, llm, is_follow_up=follow_up)
        plan, fallbacks = plan_retrieval(
            analysis,
            document_id=request.document_id,
            reranker_available=reranker is not None,
        )
        candidates, reranked = await _retrieve(
            db, owner_id, query, plan, embedding_provider, reranker, fallbacks
        )
        # The model answers the user's own words; for a follow-up it also needs
        # to know what they refer to.
        question = original
        if follow_up:
            question = f"{original}\n(Standalone meaning: {query})"
        context = await asyncio.to_thread(
            assemble_context,
            question,
            candidates,
            max_tokens=plan.max_context_tokens,
            max_chunks=plan.top_k,
        )
        answer = await rag_service.generate_answer(context, llm)
        answer = answer.model_copy(update={"query": original})

        details.update(
            retrieval_query=query,
            analysis=analysis,
            plan=plan,
            executed=ExecutedRetrieval(
                strategy=plan.strategy, reranked=reranked, fallbacks=fallbacks
            ),
        )
        # Metadata only: no question, passage or answer text.
        logger.info(
            "agentic intent=%s complexity=%s strategy=%s reranked=%s chunks=%d "
            "status=%s fallbacks=%s",
            analysis.intent if analysis else None,
            analysis.complexity if analysis else None,
            plan.strategy,
            reranked,
            answer.context_chunks,
            answer.status,
            ",".join(fallbacks) or "none",
        )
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
