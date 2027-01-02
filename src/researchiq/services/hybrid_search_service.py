"""Fuses semantic and keyword rankings with Reciprocal Rank Fusion."""

import uuid
from collections.abc import Hashable, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from researchiq.core.config import settings
from researchiq.core.observability import observe
from researchiq.schemas.search import HybridSearchResult
from researchiq.services import retrieval_service
from researchiq.services.embedding_provider import EmbeddingProvider
from researchiq.services.keyword_search_service import keyword_search
from researchiq.services.retrieval_service import chunk_fields


def reciprocal_rank_fusion[T: Hashable](
    rankings: Sequence[Sequence[T]], k: int
) -> list[tuple[T, float]]:
    """Score each item as the sum of 1 / (k + rank), with ranks starting at 1.

    Ties are broken by the item's best rank, then by first appearance.
    """
    scores: dict[T, float] = {}
    best: dict[T, int] = {}
    for ranking in rankings:
        # dict.fromkeys drops repeats, so a list counts each item once.
        for rank, item in enumerate(dict.fromkeys(ranking), start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best[item] = min(rank, best.get(item, rank))
    order = sorted(scores, key=lambda item: (-scores[item], best[item]))
    return [(item, scores[item]) for item in order]


async def hybrid_search(
    db: AsyncSession,
    owner_id: uuid.UUID,
    query: str,
    provider: EmbeddingProvider,
    top_k: int = 5,
    document_id: uuid.UUID | None = None,
) -> list[HybridSearchResult]:
    """Return the owner's best chunks according to both retrieval methods.

    Transaction behaviour is that of semantic_search and keyword_search: a
    caller's transaction is never finished.
    """
    with observe("retrieval.hybrid", as_type="retriever", candidate_k=top_k) as span:
        candidates = max(top_k, settings.hybrid_candidates)
        # Semantic first: it checks document access before paying for an embedding,
        # and holds no transaction of its own while waiting for the provider.
        semantic = await retrieval_service.semantic_search(
            db, owner_id, query, provider, candidates, document_id
        )
        keyword = await keyword_search(db, owner_id, query, candidates, document_id)

        sources = {r.chunk_id: r.model_dump(exclude={"similarity"}) for r in semantic}
        for row in keyword:
            sources.setdefault(row.id, chunk_fields(row))
        semantic_ids = [r.chunk_id for r in semantic]
        keyword_ids = [row.id for row in keyword]
        semantic_ranks = {chunk: i for i, chunk in enumerate(semantic_ids, start=1)}
        keyword_ranks = {chunk: i for i, chunk in enumerate(keyword_ids, start=1)}

        fused = reciprocal_rank_fusion([semantic_ids, keyword_ids], settings.rrf_k)
        results = [
            HybridSearchResult(
                **sources[chunk_id],
                rrf_score=score,
                semantic_rank=semantic_ranks.get(chunk_id),
                keyword_rank=keyword_ranks.get(chunk_id),
            )
            for chunk_id, score in fused[:top_k]
        ]
        span.update(
            retrieved_chunks=len(results),
            semantic_matches=len(semantic_ids),
            keyword_matches=len(keyword_ids),
        )
        return results
