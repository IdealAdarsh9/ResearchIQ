from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends

from researchiq.api.deps import CurrentUser, DbSession
from researchiq.core.config import settings
from researchiq.schemas.rag import RAGRequest, RAGResponse
from researchiq.services import rag_service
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
