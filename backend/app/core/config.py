"""
Application settings, loaded from environment variables.

Everything defaults to a free, local-only setup: SQLite, a local LLM provider,
and no paid API keys. Set ANTHROPIC_API_KEY to enable the Claude provider.
"""
import os
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
MODEL_DIR = DATA_DIR / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    app_name: str = "Finance Analyzer v2"
    environment: str = os.getenv("ENVIRONMENT", "development")

    # `or` (not a getenv default) so an empty DATABASE_URL= line falls back to SQLite.
    database_url: str = os.getenv("DATABASE_URL") or f"sqlite:///{DATA_DIR / 'app.db'}"

    # Auth
    jwt_secret: str = os.getenv("JWT_SECRET", "dev-only-insecure-secret-change-me")
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = int(os.getenv("ACCESS_TOKEN_MINUTES", "15"))
    refresh_token_days: int = int(os.getenv("REFRESH_TOKEN_DAYS", "7"))
    cookie_secure: bool = os.getenv("COOKIE_SECURE", "false").lower() == "true"

    # Comma-separated emails that receive the admin role at registration.
    admin_emails: frozenset = frozenset(
        e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()
    )

    # Upload limits
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))
    max_rows: int = int(os.getenv("MAX_ROWS", "100000"))

    # Rate limits (requests per window)
    rate_limit_auth: int = int(os.getenv("RATE_LIMIT_AUTH", "10"))
    rate_limit_upload: int = int(os.getenv("RATE_LIMIT_UPLOAD", "20"))
    rate_limit_window_s: int = 60

    # LLM: "auto" uses Claude if a key is set, otherwise the free rules engine.
    # Set LLM_PROVIDER=ollama to use a local model through Ollama.
    llm_provider: str = os.getenv("LLM_PROVIDER") or "auto"
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY") or None
    claude_haiku_model: str = os.getenv("CLAUDE_HAIKU_MODEL", "claude-haiku-5-5")
    claude_sonnet_model: str = os.getenv("CLAUDE_SONNET_MODEL", "claude-sonnet-5-5")
    llm_confidence_threshold: float = float(os.getenv("LLM_CONFIDENCE_THRESHOLD", "0.6"))

    # Ollama (free local model). Start it with `ollama serve` and pull a model first.
    ollama_host: str = os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
    ollama_model: str = os.getenv("OLLAMA_MODEL") or "qwen2.5:3b"

    # MLflow
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{DATA_DIR / 'mlflow.db'}"
    mlflow_experiment: str = "finance-analyzer"

    # CORS
    frontend_origins: list[str] = [
        o.strip() for o in os.getenv(
            "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",") if o.strip()
    ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
