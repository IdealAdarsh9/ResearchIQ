import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from researchiq.api.errors import register_error_handlers
from researchiq.api.middleware import ObservabilityMiddleware
from researchiq.api.routes.chat import router as chat_router
from researchiq.api.routes.documents import router as documents_router
from researchiq.api.routes.health import router as health_router
from researchiq.api.routes.llm import router as llm_router
from researchiq.api.routes.rag import router as rag_router
from researchiq.api.routes.search import router as search_router
from researchiq.core import observability
from researchiq.core.config import settings


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    observability.get_client()  # start (or report a problem) before traffic
    yield
    await asyncio.to_thread(observability.shutdown)


app = FastAPI(
    lifespan=lifespan,
    title=settings.app_name,
    description="Production-grade Agentic RAG Research Assistant",
    version="0.1.0",
)
register_error_handlers(app)
app.add_middleware(ObservabilityMiddleware)

app.include_router(
    health_router,
    prefix=settings.api_v1_prefix,
    tags=["Health"],
)

app.include_router(
    documents_router,
    prefix=f"{settings.api_v1_prefix}/documents",
    tags=["Documents"],
)
app.include_router(llm_router, prefix=settings.api_v1_prefix)
app.include_router(chat_router, prefix=f"{settings.api_v1_prefix}/chat", tags=["Chat"])
app.include_router(rag_router, prefix=f"{settings.api_v1_prefix}/rag", tags=["RAG"])
app.include_router(
    search_router,
    prefix=f"{settings.api_v1_prefix}/search",
    tags=["Search"],
)


@app.get("/")
async def root():
    return {
        "message": "Welcome to ResearchIQ",
        "status": "running",
    }
