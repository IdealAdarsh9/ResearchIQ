from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status

from researchiq.api.deps import CurrentUser, DbSession
from researchiq.api.routes.rag import get_llm_service
from researchiq.schemas.chat import (
    ChatMessageRequest,
    ChatSessionCreate,
    ChatSessionDetail,
    ChatSessionRead,
    ChatTurnResponse,
)
from researchiq.services import chat_service
from researchiq.services.embedding_provider import (
    EmbeddingProvider,
    get_embedding_provider,
)
from researchiq.services.llm_service import GroqLLMService
from researchiq.services.reranker_provider import (
    RerankerProvider,
    get_reranker_provider,
)

router = APIRouter()


@router.post(
    "/sessions", response_model=ChatSessionRead, status_code=status.HTTP_201_CREATED
)
async def create_session(request: ChatSessionCreate, db: DbSession, user: CurrentUser):
    return await chat_service.create_session(db, user.id, request.title)


@router.get("/sessions", response_model=list[ChatSessionRead])
async def list_sessions(
    db: DbSession,
    user: CurrentUser,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    return await chat_service.list_sessions(db, user.id, limit, offset)


@router.get("/sessions/{session_id}", response_model=ChatSessionDetail)
async def get_session(session_id: UUID, db: DbSession, user: CurrentUser):
    return await chat_service.get_session(db, user.id, session_id)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(session_id: UUID, db: DbSession, user: CurrentUser):
    await chat_service.delete_session(db, user.id, session_id)


@router.post("/sessions/{session_id}/messages", response_model=ChatTurnResponse)
async def send_message(
    session_id: UUID,
    request: ChatMessageRequest,
    db: DbSession,
    user: CurrentUser,
    llm: Annotated[GroqLLMService, Depends(get_llm_service)],
    reranker: Annotated[RerankerProvider, Depends(get_reranker_provider)],
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
):
    user_id = user.id
    await db.commit()  # hold no connection while waiting for a turn or a provider
    return await chat_service.send_message(
        db, user_id, session_id, request, provider, reranker, llm
    )
