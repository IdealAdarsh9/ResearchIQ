"""Persistent conversations on top of the existing RAG pipeline."""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from weakref import WeakValueDictionary

from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from researchiq.models import ChatMessage, ChatSession
from researchiq.schemas.chat import (
    ChatMessageRead,
    ChatMessageRequest,
    ChatSessionDetail,
    ChatSessionRead,
    ChatTurnResponse,
)
from researchiq.schemas.rag import RAGResponse
from researchiq.services import rag_service
from researchiq.services.conversation_history import Turn, standalone_query
from researchiq.services.embedding_provider import EmbeddingProvider
from researchiq.services.exceptions import (
    ChatConflictError,
    ChatSessionNotFoundError,
    ChatStorageError,
)
from researchiq.services.llm_service import GroqLLMService
from researchiq.services.reranker_provider import RerankerProvider

logger = logging.getLogger(__name__)

DEFAULT_TITLE = "New conversation"

# One turn at a time per conversation within this process, so that a second
# request sees the first one's answer. The database check covers other processes.
_locks: WeakValueDictionary[uuid.UUID, asyncio.Lock] = WeakValueDictionary()


@asynccontextmanager
async def _storage(db: AsyncSession) -> AsyncIterator[None]:
    try:
        yield
    except SQLAlchemyError as error:
        await db.rollback()
        # The full error includes message text, so log only its type.
        logger.error("Chat storage failed: %s", type(error).__name__)
        raise ChatStorageError("Conversation storage is unavailable.") from error


def _owned(owner_id: uuid.UUID, session_id: uuid.UUID):
    return select(ChatSession).where(
        ChatSession.id == session_id, ChatSession.user_id == owner_id
    )


def _not_found() -> ChatSessionNotFoundError:
    return ChatSessionNotFoundError("Conversation not found.")


async def create_session(
    db: AsyncSession, owner_id: uuid.UUID, title: str | None
) -> ChatSessionRead:
    async with _storage(db):
        session = ChatSession(user_id=owner_id, title=title or DEFAULT_TITLE)
        db.add(session)
        await db.flush()
        result = ChatSessionRead.model_validate(session)
        await db.commit()
    return result


async def list_sessions(
    db: AsyncSession, owner_id: uuid.UUID, limit: int, offset: int
) -> list[ChatSessionRead]:
    async with _storage(db):
        rows = await db.scalars(
            select(ChatSession)
            .where(ChatSession.user_id == owner_id)
            .order_by(ChatSession.updated_at.desc(), ChatSession.id)
            .limit(limit)
            .offset(offset)
        )
        return [ChatSessionRead.model_validate(row) for row in rows]


async def get_session(
    db: AsyncSession, owner_id: uuid.UUID, session_id: uuid.UUID
) -> ChatSessionDetail:
    async with _storage(db):
        session = await db.scalar(
            _owned(owner_id, session_id)
            .options(selectinload(ChatSession.messages))
            .execution_options(populate_existing=True)
        )
        if session is None:
            raise _not_found()
        return ChatSessionDetail.model_validate(session, from_attributes=True)


async def delete_session(
    db: AsyncSession, owner_id: uuid.UUID, session_id: uuid.UUID
) -> None:
    async with _storage(db):
        deleted = await db.scalar(
            delete(ChatSession)
            .where(ChatSession.id == session_id, ChatSession.user_id == owner_id)
            .returning(ChatSession.id)
        )
        if deleted is None:
            raise _not_found()
        await db.commit()  # messages are removed by the database cascade


async def _last_sequence(db: AsyncSession, session_id: uuid.UUID) -> int:
    return await db.scalar(
        select(func.coalesce(func.max(ChatMessage.sequence), 0)).where(
            ChatMessage.session_id == session_id
        )
    )


async def _load_history(
    db: AsyncSession, owner_id: uuid.UUID, session_id: uuid.UUID
) -> tuple[list[Turn], int]:
    """Recent turns as plain data, plus the last sequence number."""
    async with _storage(db):
        if await db.scalar(_owned(owner_id, session_id)) is None:
            raise _not_found()
        rows = (
            await db.execute(
                select(ChatMessage.role, ChatMessage.content)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.sequence.desc())
                .limit(50)  # the largest configurable history
            )
        ).all()
        last = await _last_sequence(db, session_id)
        await db.commit()  # hold no transaction during the provider calls
    return [Turn(r.role, r.content) for r in reversed(rows)], last


async def run_turn(
    db: AsyncSession,
    owner_id: uuid.UUID,
    session_id: uuid.UUID,
    question: str,
    produce: Callable[[list[Turn]], Awaitable[RAGResponse]],
) -> ChatTurnResponse:
    """Answer from the history and store both sides together, or store nothing."""
    lock = _locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        history, last = await _load_history(db, owner_id, session_id)
        answer = await produce(history)
        return await _save_turn(db, owner_id, session_id, last, question, answer)


async def send_message(
    db: AsyncSession,
    owner_id: uuid.UUID,
    session_id: uuid.UUID,
    request: ChatMessageRequest,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider,
    llm: GroqLLMService,
) -> ChatTurnResponse:
    """A conversational turn using the standard RAG pipeline."""

    async def produce(history: list[Turn]) -> RAGResponse:
        query = await standalone_query(history, request.query, llm)
        return await rag_service.answer_question(
            db,
            owner_id,
            query,
            embedding_provider,
            reranker,
            llm,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            document_id=request.document_id,
            max_tokens=request.max_context_tokens,
            ordering=request.ordering,
        )

    return await run_turn(db, owner_id, session_id, request.query, produce)


async def _save_turn(
    db: AsyncSession,
    owner_id: uuid.UUID,
    session_id: uuid.UUID,
    last: int,
    question: str,
    answer: RAGResponse,
) -> ChatTurnResponse:
    async with _storage(db):
        # The row lock serialises writers of this conversation.
        session = await db.scalar(
            _owned(owner_id, session_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if session is None:  # deleted while we were generating
            raise _not_found()
        if await _last_sequence(db, session_id) != last:
            await db.rollback()
            raise ChatConflictError(
                "The conversation changed while answering. Send the message again."
            )

        user_message = ChatMessage(
            session_id=session_id, sequence=last + 1, role="user", content=question
        )
        reply = ChatMessage(
            session_id=session_id,
            sequence=last + 2,
            role="assistant",
            content=answer.answer,
            citations=[c.model_dump(mode="json") for c in answer.citations],
            status=answer.status,
        )
        db.add_all([user_message, reply])
        session.updated_at = datetime.now(UTC)
        if last == 0 and session.title == DEFAULT_TITLE:
            session.title = " ".join(question.split())[:80]
        await db.flush()
        result = ChatTurnResponse(
            session_id=session_id,
            user_message=ChatMessageRead.model_validate(user_message),
            assistant_message=ChatMessageRead.model_validate(reply),
            rag=answer,
        )
        await db.commit()
    return result
