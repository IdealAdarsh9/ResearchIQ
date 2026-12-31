from pathlib import Path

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

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
