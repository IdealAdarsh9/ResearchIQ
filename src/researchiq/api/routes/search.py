from typing import Annotated

from fastapi import APIRouter, Depends

from researchiq.api.deps import CurrentUser, DbSession
from researchiq.schemas.search import (
    HybridSearchRequest,
    HybridSearchResponse,
    RerankedSearchRequest,
    RerankedSearchResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from researchiq.services import (
    hybrid_search_service,
    reranking_service,
    retrieval_service,
)
from researchiq.services.embedding_provider import (
    EmbeddingProvider,
    get_embedding_provider,
)
from researchiq.services.reranker_provider import (
    RerankerProvider,
    get_reranker_provider,
)

router = APIRouter()


@router.post("/semantic", response_model=SemanticSearchResponse)
async def semantic_search(
    request: SemanticSearchRequest,
    db: DbSession,
    user: CurrentUser,
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
):
    user_id = user.id
    # The route owns the request's transaction (opened while loading the user).
    # End it here so no database connection is held during the embedding call.
    await db.commit()
    results = await retrieval_service.semantic_search(
        db, user_id, request.query, provider, request.top_k, request.document_id
    )
    return SemanticSearchResponse(
        query=request.query, results=results, total=len(results)
    )


@router.post("/hybrid", response_model=HybridSearchResponse)
async def hybrid_search(
    request: HybridSearchRequest,
    db: DbSession,
    user: CurrentUser,
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
):
    user_id = user.id
    await db.commit()  # as above: hold no connection during the embedding call
    results = await hybrid_search_service.hybrid_search(
        db, user_id, request.query, provider, request.top_k, request.document_id
    )
    return HybridSearchResponse(
        query=request.query, results=results, total=len(results)
    )


@router.post("/reranked", response_model=RerankedSearchResponse)
async def reranked_search(
    request: RerankedSearchRequest,
    db: DbSession,
    user: CurrentUser,
    reranker: Annotated[RerankerProvider, Depends(get_reranker_provider)],
    provider: Annotated[EmbeddingProvider, Depends(get_embedding_provider)],
):
    user_id = user.id
    await db.commit()  # as above: hold no connection during provider calls
    results = await reranking_service.reranked_search(
        db,
        user_id,
        request.query,
        provider,
        reranker,
        request.top_k,
        request.candidate_k,
        request.document_id,
    )
    return RerankedSearchResponse(
        query=request.query, results=results, total=len(results)
    )
