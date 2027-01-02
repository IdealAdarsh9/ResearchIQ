from dataclasses import dataclass

import groq
from groq import AsyncGroq

from researchiq.core.config import settings
from researchiq.core.observability import observe
from researchiq.services.exceptions import LLMProviderError, LLMTimeoutError


@dataclass(frozen=True)
class Completion:
    text: str
    truncated: bool  # the token limit was reached before the model finished


class GroqLLMService:
    def __init__(self) -> None:
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not configured")

        self.client = AsyncGroq(
            api_key=settings.groq_api_key, timeout=settings.llm_timeout_seconds
        )
        self.model = settings.groq_model

    async def complete(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful research assistant.",
        max_tokens: int | None = None,
    ) -> Completion:
        """Request one completion. The SDK retries transient failures."""
        with observe(
            "llm.completion",
            as_type="generation",
            model=self.model,
            max_output_tokens=max_tokens,
        ) as span:
            limit = {} if max_tokens is None else {"max_completion_tokens": max_tokens}
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                    **limit,
                )
            except groq.APITimeoutError as error:
                raise LLMTimeoutError("LLM provider timed out.") from error
            except groq.GroqError as error:
                # Provider messages may echo the prompt, so they are not passed on.
                raise LLMProviderError("LLM provider request failed.") from error

            choice = response.choices[0]
            usage = getattr(response, "usage", None)
            span.update(
                usage=None
                if usage is None
                else {
                    "input": usage.prompt_tokens,
                    "output": usage.completion_tokens,
                    "total": usage.total_tokens,
                },
                finish_reason=choice.finish_reason,
            )
            return Completion(
                text=choice.message.content or "",
                truncated=choice.finish_reason == "length",
            )

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful research assistant.",
    ) -> str:
        return (await self.complete(prompt, system_prompt)).text
