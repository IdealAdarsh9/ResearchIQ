from pathlib import Path
from typing import Literal

import tiktoken
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/researchiq/core/config.py -> project root is three levels above core/
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    app_name: str = "ResearchIQ"
    environment: str = "development"
    api_v1_prefix: str = "/api/v1"

    database_url: str

    # LLM configuration
    llm_provider: str = "groq"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"
    llm_timeout_seconds: float = Field(default=60, gt=0)
    # Upper limit for a RAG answer, including the model's reasoning tokens.
    rag_max_answer_tokens: int = Field(default=2048, ge=256, le=32_000)

    # Embeddings (separate from the LLM credentials above)
    embedding_provider: str = "gemini"
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "gemini-embedding-2"
    # Must match the vector column size; changing it requires a migration.
    embedding_dimensions: int = 768
    embedding_batch_size: int = Field(default=20, ge=1, le=100)
    embedding_max_retries: int = Field(default=3, ge=0, le=8)
    embedding_timeout_seconds: float = Field(default=30, gt=0)

    # Hybrid search: RRF constant, and how many results each method contributes.
    rrf_k: int = Field(default=60, ge=1)
    # At least the largest allowed top_k.
    hybrid_candidates: int = Field(default=50, ge=50, le=500)

    # Reranking (cross-encoder). Only needed by /search/reranked.
    reranker_provider: str = "cohere"
    reranker_api_key: SecretStr | None = None
    reranker_model: str = "rerank-v5.0-fast"
    reranker_timeout_seconds: float = Field(default=10, gt=0)
    reranker_max_retries: int = Field(default=2, ge=0, le=5)
    # Limits on what one request may send to the provider.
    reranker_max_candidates: int = Field(default=50, ge=1, le=100)
    reranker_max_document_chars: int = Field(default=8000, ge=500)
    reranker_max_total_chars: int = Field(default=200_000, ge=8000)

    # Context assembly. These limit the evidence passed to an LLM; they are not
    # the model's context window. The prompt and answer need room on top.
    context_max_tokens: int = Field(default=4000, ge=100, le=32_000)
    context_max_chunks: int = Field(default=10, ge=1, le=50)
    context_tokenizer: str = "cl100k_base"
    context_ordering_strategy: Literal["relevance", "document"] = "relevance"

    # Conversation history used to understand follow-up questions.
    chat_history_max_messages: int = Field(default=6, ge=0, le=50)
    chat_history_max_tokens: int = Field(default=1500, ge=100, le=8000)

    # Agentic retrieval planning. Plans never exceed the limits above.
    agentic_default_strategy: Literal["hybrid", "semantic"] = "hybrid"
    agentic_max_candidates: int = Field(default=40, ge=10, le=50)
    agentic_default_context_tokens: int = Field(default=4000, ge=100, le=32_000)
    query_analysis_timeout_seconds: float = Field(default=10, gt=0, le=60)

    # Evidence evaluation and self-correction. Retry candidates are capped by
    # agentic_max_candidates.
    max_retrieval_retries: int = Field(default=1, ge=0, le=2)
    evaluation_timeout_seconds: float = Field(default=20, gt=0, le=60)
    min_relevance_score: float = Field(default=0.6, ge=0, le=1)
    min_coverage_score: float = Field(default=0.7, ge=0, le=1)

    # Tracing with Langfuse (optional). Only metadata is sent.
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_sample_rate: float = Field(default=1.0, ge=0, le=1)
    langfuse_timeout_seconds: int = Field(default=5, ge=1, le=60)

    storage_dir: Path = PROJECT_ROOT / "storage" / "documents"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_pdf_pages: int = 500
    max_extracted_chars: int = 2_000_000

    # Minimum of 16 so one multi-token character always fits in a chunk.
    chunk_size_tokens: int = Field(default=800, ge=16, le=8000)
    chunk_overlap_tokens: int = Field(default=120, ge=0)

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("context_tokenizer")
    @classmethod
    def check_tokenizer(cls, value: str) -> str:
        if value not in tiktoken.list_encoding_names():
            raise ValueError(f"Unknown tiktoken encoding: {value}")
        return value

    @model_validator(mode="after")
    def check_chunk_overlap(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be less than chunk_size_tokens")
        return self

    @model_validator(mode="after")
    def check_embedding_dimensions(self) -> "Settings":
        if self.embedding_dimensions != 768:
            raise ValueError(
                "embedding_dimensions must be 768, the size of the database column"
            )
        return self


settings = Settings()
