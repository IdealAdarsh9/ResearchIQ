
from fastapi import FastAPI

from researchiq.core.config import settings
from researchiq.api.routes.health import router as health_router
from researchiq.api.routes.documents import router as documents_router


app = FastAPI(
    title=settings.app_name,
    description="Production-grade Agentic RAG Research Assistant",
    version="0.1.0",
)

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


@app.get("/")
async def root():
    return {
        "message": "Welcome to ResearchIQ",
        "status": "running",
    }
