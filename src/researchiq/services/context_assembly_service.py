"""Turns reranked chunks into a token-budgeted, attributed context for an LLM.

Passage text comes from uploaded documents and is untrusted. It is delimited and
cannot forge the delimiters, but that does not by itself stop prompt injection:
whatever prompt uses this context must tell the model to treat it as data.
"""

import asyncio
import re
import uuid
from collections.abc import Sequence
from functools import lru_cache

import tiktoken
from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.config import settings
from researchiq.core.observability import observe
from researchiq.schemas.search import (
    AssembledContext,
    ContextOrdering,
    ContextSource,
    OmittedChunks,
    RerankedSearchResult,
)
from researchiq.services import reranking_service
from researchiq.services.embedding_provider import EmbeddingProvider
from researchiq.services.reranker_provider import RerankerProvider

# Text that could be mistaken for our own structure.
MARKERS = re.compile(r"<(?=\s*/?\s*passage)|\[(?=\s*Source\s+\d)", re.IGNORECASE)


@lru_cache
def _encoding(name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def count_tokens(text: str) -> int:
    # Documents may literally contain strings such as "<|endoftext|>".
    encoding = _encoding(settings.context_tokenizer)
    return len(encoding.encode(text, disallowed_special=()))


def _neutralise(content: str) -> str:
    """Swap the opening character of look-alike markers; the words are unchanged."""
    return MARKERS.sub(lambda m: "‹" if m[0] == "<" else "(", content)


def _label(chunk: RerankedSearchResult, source_id: int) -> str:
    # The name comes from the uploaded file name, so it is untrusted too.
    name = " ".join(re.sub(r"[\[\]<>]", " ", chunk.document_name).split())[:200]
    pages = ""
    if chunk.page_number is not None:
        if chunk.page_end in (None, chunk.page_number):
            pages = f", page {chunk.page_number}"
        else:
            pages = f", pages {chunk.page_number}-{chunk.page_end}"
    return f"[Source {source_id}: {name}{pages}]"


def _render(chunks: Sequence[RerankedSearchResult]) -> str:
    return "\n\n".join(
        f"{_label(c, i)}\n<passage>\n{_neutralise(c.content)}\n</passage>"
        for i, c in enumerate(chunks, start=1)
    )


def _order(
    chunks: list[RerankedSearchResult], ordering: ContextOrdering
) -> list[RerankedSearchResult]:
    """Input is best first. "document" groups by document, best document first."""
    if ordering == "relevance":
        return chunks
    rank: dict[uuid.UUID, int] = {}
    for chunk in chunks:
        rank.setdefault(chunk.document_id, len(rank))
    return sorted(chunks, key=lambda c: (rank[c.document_id], c.chunk_index))


def _is_duplicate(
    chunk: RerankedSearchResult, selected: list[RerankedSearchResult]
) -> bool:
    text = chunk.content.strip()
    for other in selected:
        if chunk.chunk_id == other.chunk_id or text == other.content.strip():
            return True
        # Wholly contained in a selected passage of the same document: nothing new.
        # Partial overlap between neighbouring chunks is deliberately kept.
        if chunk.document_id == other.document_id and text in other.content:
            return True
    return False


def assemble_context(
    query: str,
    candidates: Sequence[RerankedSearchResult],
    *,
    max_tokens: int | None = None,
    max_chunks: int | None = None,
    ordering: ContextOrdering | None = None,
) -> AssembledContext:
    """Select whole passages, best first, while the rendered context fits.

    A passage that does not fit is skipped, never cut, and smaller lower-ranked
    passages may still be included.
    """
    with observe("context_assembly", candidates=len(candidates)) as span:
        max_tokens = settings.context_max_tokens if max_tokens is None else max_tokens
        max_chunks = settings.context_max_chunks if max_chunks is None else max_chunks
        ordering = ordering or settings.context_ordering_strategy
        if max_tokens < 1 or max_chunks < 1:
            raise ValueError("max_tokens and max_chunks must be positive.")

        selected: list[RerankedSearchResult] = []
        omitted = OmittedChunks()
        # A stable sort: candidates without a rerank score keep their retrieval order.
        for chunk in sorted(candidates, key=lambda c: -(c.rerank_score or 0.0)):
            if len(selected) == max_chunks:
                break
            if not chunk.content.strip():
                continue
            if _is_duplicate(chunk, selected):
                omitted.duplicates += 1
                continue
            # Count the exact final text: labels, delimiters and order included.
            if count_tokens(_render(_order([*selected, chunk], ordering))) > max_tokens:
                omitted.over_budget += 1
                continue
            selected.append(chunk)

        ordered = _order(selected, ordering)
        context = _render(ordered)
        result = AssembledContext(
            query=query,
            context=context,
            sources=[
                ContextSource(source_id=i, **c.model_dump(exclude={"content"}))
                for i, c in enumerate(ordered, start=1)
            ],
            total_chunks=len(ordered),
            total_tokens=count_tokens(context),
            max_tokens=max_tokens,
            ordering=ordering,
            omitted=omitted,
        )
        span.update(
            context_chunks=result.total_chunks,
            context_tokens=result.total_tokens,
            max_context_tokens=max_tokens,
            omitted_duplicates=omitted.duplicates,
            omitted_over_budget=omitted.over_budget,
        )
        return result


async def build_context(
    db: AsyncSession,
    owner_id: uuid.UUID,
    query: str,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider,
    *,
    top_k: int,
    candidate_k: int,
    document_id: uuid.UUID | None = None,
    max_tokens: int | None = None,
    ordering: ContextOrdering | None = None,
) -> AssembledContext:
    """Retrieve, rerank and assemble. Ownership is enforced by retrieval."""
    # Keep every reranked candidate, so that a duplicate or oversized passage can
    # be replaced by the next one. The provider scores them all either way.
    candidates = await reranking_service.reranked_search(
        db,
        owner_id,
        query,
        embedding_provider,
        reranker,
        candidate_k,
        candidate_k,
        document_id,
    )
    # Token counting is CPU-bound, so keep it off the event loop.
    return await asyncio.to_thread(
        assemble_context,
        query,
        candidates,
        max_tokens=max_tokens,
        max_chunks=min(top_k, settings.context_max_chunks),
        ordering=ordering,
    )
