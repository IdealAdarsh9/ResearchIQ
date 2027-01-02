"""Talks to the embedding API: request format, retries and response validation."""

import asyncio
import importlib
import logging
import math
import random
from collections.abc import AsyncIterator
from typing import Protocol

import httpx
from google import genai
from google.genai import errors, types

from researchiq.core.config import settings
from researchiq.core.observability import observe
from researchiq.services.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingProviderError,
)

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


def _transport_errors() -> tuple[type[Exception], ...]:
    """Network exceptions of whichever HTTP library the SDK is using."""
    found: list[type[Exception]] = [httpx.TransportError, OSError, TimeoutError]
    for module_name in ("httpx2", "aiohttp"):
        try:
            library = importlib.import_module(module_name)
        except ImportError:
            continue
        found.append(
            library.TransportError if module_name == "httpx2" else library.ClientError
        )
    return tuple(found)


TRANSPORT_ERRORS = _transport_errors()


class EmbeddingProvider(Protocol):
    name: str
    model: str
    dimensions: int

    async def embed_documents(
        self, documents: list[tuple[str, str]]
    ) -> list[list[float]]:
        """Embed (title, text) pairs, returning one vector per pair in order."""
        ...

    async def embed_query(self, query: str) -> list[float]:
        """Embed a search query so it can be compared with document vectors."""
        ...


def validate_vectors(
    vectors: list[list[float] | None], expected_count: int, dimensions: int
) -> list[list[float]]:
    if len(vectors) != expected_count:
        raise EmbeddingProviderError("Provider returned the wrong number of vectors.")
    for vector in vectors:
        if not vector or len(vector) != dimensions:
            raise EmbeddingProviderError("Provider returned unexpected dimensions.")
        if not all(math.isfinite(v) for v in vector) or not any(vector):
            raise EmbeddingProviderError("Provider returned an invalid vector.")
    return vectors


class GeminiEmbeddingProvider:
    name = "gemini"

    def __init__(
        self,
        client: genai.Client,
        model: str,
        dimensions: int,
        max_retries: int,
    ) -> None:
        self.client = client
        self.model = model
        self.dimensions = dimensions
        self.max_retries = max_retries

    async def embed_documents(
        self, documents: list[tuple[str, str]]
    ) -> list[list[float]]:
        return await self._embed(
            [f"title: {title} | text: {text}" for title, text in documents]
        )

    async def embed_query(self, query: str) -> list[float]:
        [vector] = await self._embed([f"task: search result | query: {query}"])
        return vector

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        # gemini-embedding-2 takes the task as a text prefix. Each text needs its
        # own Content object, otherwise the inputs are merged into one vector.
        with observe(
            "embedding", as_type="embedding", model=self.model, inputs=len(texts)
        ):
            return await self._request(texts)

    async def _request(self, texts: list[str]) -> list[list[float]]:
        contents = [
            types.Content(parts=[types.Part.from_text(text=text)]) for text in texts
        ]
        config = types.EmbedContentConfig(output_dimensionality=self.dimensions)

        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.aio.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except (errors.APIError, *TRANSPORT_ERRORS) as error:
                status = getattr(error, "code", None)
                retryable = status is None or status in RETRYABLE_STATUS
                if not retryable or attempt == self.max_retries:
                    # Log the status only: error bodies could echo document text.
                    logger.warning("Embedding request failed (status=%s)", status)
                    reason = "rate limit reached" if status == 429 else "request failed"
                    raise EmbeddingProviderError(
                        f"Embedding provider {reason}."
                    ) from error
                delay = min(2**attempt, 30) + random.random()
                logger.info("Retrying embeddings (status=%s) in %.1fs", status, delay)
                await asyncio.sleep(delay)

        return validate_vectors(
            [e.values for e in response.embeddings or []],
            len(texts),
            self.dimensions,
        )


async def get_embedding_provider() -> AsyncIterator[EmbeddingProvider]:
    """FastAPI dependency. Tests override it with a fake."""
    if settings.embedding_provider != "gemini":
        raise EmbeddingConfigurationError("EMBEDDING_PROVIDER must be 'gemini'.")
    key = settings.embedding_api_key
    if key is None or not key.get_secret_value():
        raise EmbeddingConfigurationError("EMBEDDING_API_KEY is not configured.")

    client = genai.Client(
        api_key=key.get_secret_value(),
        http_options=types.HttpOptions(
            timeout=int(settings.embedding_timeout_seconds * 1000)
        ),
    )
    try:
        yield GeminiEmbeddingProvider(
            client,
            settings.embedding_model,
            settings.embedding_dimensions,
            settings.embedding_max_retries,
        )
    finally:
        await client.aio.aclose()
