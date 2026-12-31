"""Token-based chunking with page tracking, plus its persistence."""

import asyncio
import uuid
from dataclasses import dataclass
from functools import lru_cache

import tiktoken
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.config import settings
from researchiq.models import DocumentChunk, DocumentVersion
from researchiq.services import documents
from researchiq.services.exceptions import DocumentNotReadyError

ENCODING_NAME = "cl100k_base"
PAGE_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class ChunkData:
    chunk_index: int
    content: str
    token_count: int
    page_start: int | None
    page_end: int | None
    # Character ranges within each source page's text.
    sources: list[dict]


@lru_cache(maxsize=1)
def get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def _encode(text: str) -> list[int]:
    # Documents may literally contain strings such as "<|endoftext|>".
    return get_encoding().encode(text, disallowed_special=())


def _join_pages(pages: list[dict]) -> tuple[str, list[tuple[int | None, int, int]]]:
    parts: list[str] = []
    spans: list[tuple[int | None, int, int]] = []
    position = 0
    for page in pages:
        text = page["text"]
        if not text.strip():
            continue
        if parts:
            position += len(PAGE_SEPARATOR)
        spans.append((page["page"], position, position + len(text)))
        parts.append(text)
        position += len(text)
    return PAGE_SEPARATOR.join(parts), spans


def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[ChunkData]:
    """Split page texts into overlapping chunks of at most chunk_size tokens.

    Token windows choose the boundaries, but content is sliced from the original
    string. Decoding token slices could corrupt characters split across tokens.
    """
    if chunk_size < 16 or not 0 <= overlap < chunk_size:
        raise ValueError("Need chunk_size >= 16 and 0 <= overlap < chunk_size.")

    text, spans = _join_pages(pages)
    tokens = _encode(text)
    if not tokens:
        return []

    # offsets[i] is the character position where token i starts.
    _, offsets = get_encoding().decode_with_offsets(tokens)
    offsets.append(len(text))

    chunks: list[ChunkData] = []
    start = 0
    while True:
        end = min(start + chunk_size, len(tokens))
        piece = text[offsets[start] : offsets[end]]
        # Re-encoding a slice can differ slightly at its edges: enforce the limit.
        while len(_encode(piece)) > chunk_size:
            end -= 1
            piece = text[offsets[start] : offsets[end]]

        content = piece.strip()
        if content:
            begin = offsets[start] + len(piece) - len(piece.lstrip())
            finish = begin + len(content)
            sources = [
                {
                    "page": number,
                    "start_char": max(begin, first) - first,
                    "end_char": min(finish, last) - first,
                }
                for number, first, last in spans
                if begin < last and finish > first
            ]
            numbers = [s["page"] for s in sources if s["page"] is not None]
            chunks.append(
                ChunkData(
                    chunk_index=len(chunks),
                    content=content,
                    token_count=len(_encode(content)),
                    page_start=min(numbers, default=None),
                    page_end=max(numbers, default=None),
                    sources=sources,
                )
            )

        if end >= len(tokens):
            return chunks

        next_start = max(end - overlap, start + 1)
        # Tokens inside one character share an offset; move past it.
        while offsets[next_start] <= offsets[start]:
            next_start += 1
        start = next_start


async def chunk_document(
    db: AsyncSession, owner_id: uuid.UUID, document_id: uuid.UUID
) -> tuple[DocumentVersion, int, bool]:
    """Return (version, chunk count, whether chunks were created now)."""
    document = await documents.get_document(db, owner_id, document_id)
    if document.status != "completed":
        raise DocumentNotReadyError("Process the document before chunking it.")

    # The row lock makes concurrent requests for one version wait their turn.
    version = await documents.get_latest_version(db, document_id, for_update=True)
    if version is None or version.pages is None:
        raise DocumentNotReadyError("The document has no extracted text.")

    existing = await count_chunks(db, version.id)
    if existing:
        await db.commit()  # release the lock
        return version, existing, False

    # Tokenizing is CPU-bound, so keep it off the event loop.
    chunks = await asyncio.to_thread(
        chunk_pages,
        version.pages,
        settings.chunk_size_tokens,
        settings.chunk_overlap_tokens,
    )
    db.add_all(
        DocumentChunk(
            document_id=document_id,
            document_version_id=version.id,
            chunk_index=c.chunk_index,
            content=c.content,
            token_count=c.token_count,
            page_start=c.page_start,
            page_end=c.page_end,
            chunk_metadata={
                "tokenizer": ENCODING_NAME,
                "chunk_size": settings.chunk_size_tokens,
                "chunk_overlap": settings.chunk_overlap_tokens,
                "sources": c.sources,
            },
        )
        for c in chunks
    )
    await db.commit()
    return version, len(chunks), True


async def count_chunks(db: AsyncSession, version_id: uuid.UUID) -> int:
    return await db.scalar(
        select(func.count())
        .select_from(DocumentChunk)
        .where(DocumentChunk.document_version_id == version_id)
    )


async def list_chunks(
    db: AsyncSession,
    owner_id: uuid.UUID,
    document_id: uuid.UUID,
    limit: int,
    offset: int,
) -> tuple[DocumentVersion | None, int, list[DocumentChunk]]:
    await documents.get_document(db, owner_id, document_id)
    version = await documents.get_latest_version(db, document_id)
    if version is None:
        return None, 0, []
    rows = await db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_version_id == version.id)
        .order_by(DocumentChunk.chunk_index)
        .limit(limit)
        .offset(offset)
    )
    return version, await count_chunks(db, version.id), list(rows)
