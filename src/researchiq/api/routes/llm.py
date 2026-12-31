
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from researchiq.services.llm_service import GroqLLMService

router = APIRouter(prefix="/llm", tags=["LLM"])


class LLMRequest(BaseModel):
    prompt: str


class LLMResponse(BaseModel):
    answer: str
    model: str


@router.post("/generate", response_model=LLMResponse)
async def generate_response(request: LLMRequest):
    try:
        service = GroqLLMService()
        answer = await service.generate(request.prompt)

        return LLMResponse(
            answer=answer,
            model=service.model,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="LLM provider request failed",
        ) from exc
