
import asyncio

from researchiq.services.llm_service import GroqLLMService


async def main():
    llm = GroqLLMService()

    answer = await llm.generate(
        "Explain Retrieval-Augmented Generation in three sentences."
    )

    print("\nGroq response:\n")
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
