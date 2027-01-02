from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends

from researchiq.api.deps import CurrentUser, DbSession
from researchiq.core.config import settings
from researchiq.schemas.agentic import (
    AgenticRequest,
    AgenticResponse,
    EvaluateRequest,
    EvaluateResponse,
)
from researchiq.schemas.rag import RAGRequest, RAGResponse
from researchiq.services import agentic_rag_service, rag_service
from researchiq.services.embedding_provider import (
    EmbeddingProvider,
    get_embedding_provider,
)
from researchiq.services.exceptions import LLMConfigurationError
from researchiq.services.llm_service import GroqLLMService
from researchiq.services.reranker_provider import (
    RerankerProvider,
    get_reranker_provider,
)

router = APIRouter()


async def get_llm_service() -> AsyncIterator[GroqLLMService]:
    """FastAPI dependency. Tests override it with a fake."""
    if settings.llm_provider != "groq":
        raise LLMConfigurationError("LLM_PROVIDER must be 'groq'.")
    if not settings.groq_api_key:
        raise LLMConfigurationError("GROQ_API_KEY is not configured.")
    service = GroqLLMService()
    try:
        yield service
    finally:
        await service.client.close()


async def get_optional_reranker() -> AsyncIterator[RerankerProvider | None]:
    """The reranker if configured; agentic plans work without one."""
    key = settings.reranker_api_key
    if settings.reranker_provider != "cohere" or not (key and key.get_secret_value()):
        yield None
        return
    async with asynccontextmanager(get_reranker_provider)() as provider:
        yield provider


@router.post("/agentic/ask", response_model=AgenticResponse)
async def agentic_ask(
    request: AgenticRequest,
    db: DbSession,
    user: CurrentUser,
    llm: Annotated[GroqLLMService, Depends(get_llm_service)],
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
    reranker: Annotated[RerankerProvider | None, Depends(get_optional_reranker)],
):
    user_id = user.id
    await db.commit()  # hold no connection during provider calls
    return await agentic_rag_service.ask(db, user_id, request, provider, reranker, llm)


@router.post("/agentic/evaluate", response_model=EvaluateResponse)
async def agentic_evaluate(
    request: EvaluateRequest,
    db: DbSession,
    user: CurrentUser,
    llm: Annotated[GroqLLMService, Depends(get_llm_service)],
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
    reranker: Annotated[RerankerProvider | None, Depends(get_optional_reranker)],
):
    """Retrieve, judge and (if needed) retry, without generating an answer."""
    user_id = user.id
    await db.commit()
    return await agentic_rag_service.evaluate(
        db, user_id, request, provider, reranker, llm
    )


@router.post("/ask", response_model=RAGResponse)
async def ask(
    request: RAGRequest,
    db: DbSession,
    user: CurrentUser,
    # Checked before retrieval, so a missing key costs no provider calls.
    llm: Annotated[GroqLLMService, Depends(get_llm_service)],
    reranker: Annotated[RerankerProvider, Depends(get_reranker_provider)],
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
):
    user_id = user.id
    await db.commit()  # hold no connection during provider calls
    return await rag_service.answer_question(
        db,
        user_id,
        request.query,
        provider,
        reranker,
        llm,
        top_k=request.top_k,
        candidate_k=request.candidate_k,
        document_id=request.document_id,
        max_tokens=request.max_context_tokens,
        ordering=request.ordering,
    )
