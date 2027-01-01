from typing import Annotated

from fastapi import APIRouter, Depends

from researchiq.api.deps import CurrentUser, DbSession
from researchiq.schemas.search import SemanticSearchRequest, SemanticSearchResponse
from researchiq.services import retrieval_service
from researchiq.services.embedding_provider import (
    EmbeddingProvider,
    get_embedding_provider,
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
