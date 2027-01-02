from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints

from researchiq.schemas.rag import Citation, RAGRequest, RAGResponse

Title = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


class ChatSessionCreate(BaseModel):
    # Without a title, the first question becomes the title.
    title: Title | None = None


class ChatSessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ChatMessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: Literal["user", "assistant"]
    content: str
    citations: list[Citation] | None
    status: str | None
    created_at: datetime


class ChatSessionDetail(ChatSessionRead):
    messages: list[ChatMessageRead]


class ChatMessageRequest(RAGRequest):
    """Same fields and validation as /rag/ask; `query` is the new message."""


class ChatTurnResponse(BaseModel):
    session_id: UUID
    user_message: ChatMessageRead
    assistant_message: ChatMessageRead
    # Its `query` is the standalone question that was actually searched.
    rag: RAGResponse
