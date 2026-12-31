from pathlib import Path

from pydantic import Field, model_validator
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

    @model_validator(mode="after")
    def check_chunk_overlap(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be less than chunk_size_tokens")
        return self


settings = Settings()
