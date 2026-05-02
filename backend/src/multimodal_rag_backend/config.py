from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:e4b"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 60.0
DEFAULT_GROQ_MODEL = "qwen/qwen3-32b"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_GEMINI_OUTPUT_DIMENSIONALITY = 1536


@dataclass(frozen=True)
class BackendConfig:
    app_data_root: Path | None
    qdrant_base_url: str | None
    gemini_base_url: str
    gemini_embedding_model: str
    gemini_output_dimensionality: int | None
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    gemini_api_key: str | None
    groq_api_key: str | None
    groq_model: str
    groq_fallback_enabled: bool


def load_config() -> BackendConfig:
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
    app_data_root = os.getenv("APP_DATA_ROOT")

    return BackendConfig(
        app_data_root=Path(app_data_root).expanduser() if app_data_root else None,
        qdrant_base_url=os.getenv("QDRANT_BASE_URL"),
        gemini_base_url=os.getenv("GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL),
        gemini_embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL
        ),
        gemini_output_dimensionality=int(
            os.getenv(
                "GEMINI_OUTPUT_DIMENSIONALITY",
                str(DEFAULT_GEMINI_OUTPUT_DIMENSIONALITY),
            )
        ),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        ollama_model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        ollama_timeout_seconds=float(
            os.getenv("OLLAMA_TIMEOUT_SECONDS", str(DEFAULT_OLLAMA_TIMEOUT_SECONDS))
        ),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        groq_fallback_enabled=os.getenv("GROQ_FALLBACK_ENABLED", "false").lower()
        in {"1", "true", "yes", "on"},
    )
