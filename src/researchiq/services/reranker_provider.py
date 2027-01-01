"""Talks to a cross-encoder reranking API: requests, retries and parsing."""

import asyncio
import logging
import math
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import httpx

from researchiq.core.config import settings
from researchiq.services.exceptions import (
    RerankerConfigurationError,
    RerankerProviderError,
    RerankerTimeoutError,
)

logger = logging.getLogger(__name__)

COHERE_URL = "https://api.cohere.com/v2/rerank"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


@dataclass(frozen=True)
class RerankScore:
    index: int  # position of the document in the request
    score: float


class RerankerProvider(Protocol):
    async def rerank(self, query: str, documents: list[str]) -> list[RerankScore]:
        """Score every document against the query."""
        ...


class CohereRerankerProvider:
    def __init__(
        self, client: httpx.AsyncClient, api_key: str, model: str, max_retries: int
    ) -> None:
        self.client = client
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries

    async def rerank(self, query: str, documents: list[str]) -> list[RerankScore]:
        payload = {"model": self.model, "query": query, "documents": documents}
        headers = {"Authorization": f"Bearer {self.api_key}"}

        for attempt in range(self.max_retries + 1):
            status = None
            try:
                response = await self.client.post(
                    COHERE_URL, json=payload, headers=headers
                )
                status = response.status_code
                if status == 200:
                    return self._parse(response)
                failure = RerankerProviderError("Reranking provider request failed.")
                retryable = status in RETRYABLE_STATUS
            except httpx.TimeoutException:
                failure = RerankerTimeoutError("Reranking provider timed out.")
                retryable = True
            except httpx.HTTPError:
                failure = RerankerProviderError("Reranking provider request failed.")
                retryable = True

            if not retryable or attempt == self.max_retries:
                # Log the status only: error bodies could echo document text.
                logger.warning("Rerank request failed (status=%s)", status)
                raise failure
            await asyncio.sleep(min(2**attempt, 10) + random.random())

        raise AssertionError("unreachable")

    @staticmethod
    def _parse(response: httpx.Response) -> list[RerankScore]:
        try:
            scores = [
                RerankScore(item["index"], item["relevance_score"])
                for item in response.json()["results"]
            ]
            valid = all(
                type(s.index) is int
                and type(s.score) in (int, float)
                and math.isfinite(s.score)
                and 0 <= s.score <= 1
                for s in scores
            )
        except (ValueError, KeyError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise RerankerProviderError("Reranking provider returned invalid data.")
        return scores


async def get_reranker_provider() -> AsyncIterator[RerankerProvider]:
    """FastAPI dependency. Tests override it with a fake."""
    if settings.reranker_provider != "cohere":
        raise RerankerConfigurationError("RERANKER_PROVIDER must be 'cohere'.")
    key = settings.reranker_api_key
    if key is None or not key.get_secret_value():
        raise RerankerConfigurationError("RERANKER_API_KEY is not configured.")

    async with httpx.AsyncClient(timeout=settings.reranker_timeout_seconds) as client:
        yield CohereRerankerProvider(
            client,
            key.get_secret_value(),
            settings.reranker_model,
            settings.reranker_max_retries,
        )
