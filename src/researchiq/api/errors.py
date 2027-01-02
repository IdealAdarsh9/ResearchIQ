from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from researchiq.services import exceptions

STATUS_CODES: dict[type[Exception], int] = {
    exceptions.InvalidUploadError: 400,
    exceptions.DocumentNotFoundError: 404,
    exceptions.ProcessingConflictError: 409,
    exceptions.DocumentNotReadyError: 409,
    exceptions.FileTooLargeError: 413,
    exceptions.EmbeddingProviderError: 502,
    exceptions.EmbeddingConfigurationError: 503,
    exceptions.RetrievalError: 503,
    exceptions.RerankerProviderError: 502,
    exceptions.RerankerConfigurationError: 503,
    exceptions.RerankerTimeoutError: 504,
    exceptions.LLMProviderError: 502,
    exceptions.LLMConfigurationError: 503,
    exceptions.LLMTimeoutError: 504,
    exceptions.EvaluationError: 502,
    exceptions.ChatSessionNotFoundError: 404,
    exceptions.ChatConflictError: 409,
    exceptions.ChatStorageError: 503,
}


def register_error_handlers(app: FastAPI) -> None:
    async def handle(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=STATUS_CODES[type(error)], content={"detail": str(error)}
        )

    for error_type in STATUS_CODES:
        app.add_exception_handler(error_type, handle)
