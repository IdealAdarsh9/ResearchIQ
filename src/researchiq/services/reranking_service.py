"""Reorders hybrid search candidates by cross-encoder relevance."""

import math
import uuid
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.config import settings
from researchiq.core.observability import observe
from researchiq.schemas.search import HybridSearchResult, RerankedSearchResult
from researchiq.services import hybrid_search_service
from researchiq.services.embedding_provider import EmbeddingProvider
from researchiq.services.exceptions import RerankerProviderError
from researchiq.services.reranker_provider import RerankerProvider


def _select(
    candidates: Sequence[HybridSearchResult],
) -> tuple[list[HybridSearchResult], list[str]]:
    """Drop duplicates and blanks, then apply the payload limits.

    Candidates arrive best first, so anything over a limit is the weakest.
    """
    chosen: list[HybridSearchResult] = []
    documents: list[str] = []
    seen: set[uuid.UUID] = set()
    total = 0
    for candidate in candidates:
        if len(chosen) == settings.reranker_max_candidates:
            break
        if candidate.chunk_id in seen or not candidate.content.strip():
            continue
        # Truncation affects only what is sent; results keep the full content.
        text = candidate.content[: settings.reranker_max_document_chars]
        if total + len(text) > settings.reranker_max_total_chars:
            break
        total += len(text)
        seen.add(candidate.chunk_id)
        chosen.append(candidate)
        documents.append(text)
    return chosen, documents


async def rerank(
    query: str,
    candidates: Sequence[HybridSearchResult],
    provider: RerankerProvider,
    top_k: int,
) -> list[RerankedSearchResult]:
    """Return the top_k candidates, most relevant first."""
    with observe(
        "reranking", candidates=len(candidates), model=getattr(provider, "model", None)
    ) as span:
        chosen, documents = _select(candidates)
        if not chosen:
            return []

        scores = await provider.rerank(query, documents)
        # Every document must be scored exactly once.
        if sorted(s.index for s in scores) != list(range(len(chosen))) or not all(
            math.isfinite(s.score) for s in scores
        ):
            raise RerankerProviderError("Reranking provider returned invalid data.")

        span.update(scored_chunks=len(scores))
        # Ties keep the hybrid order.
        ordered = sorted(scores, key=lambda s: (-s.score, s.index))
        return [
            RerankedSearchResult(**chosen[s.index].model_dump(), rerank_score=s.score)
            for s in ordered[:top_k]
        ]


async def reranked_search(
    db: AsyncSession,
    owner_id: uuid.UUID,
    query: str,
    embedding_provider: EmbeddingProvider,
    reranker: RerankerProvider,
    top_k: int,
    candidate_k: int,
    document_id: uuid.UUID | None = None,
) -> list[RerankedSearchResult]:
    """Hybrid retrieval, then reranking. Ownership is enforced by retrieval."""
    candidates = await hybrid_search_service.hybrid_search(
        db, owner_id, query, embedding_provider, candidate_k, document_id
    )
    return await rerank(query, candidates, reranker, top_k)
