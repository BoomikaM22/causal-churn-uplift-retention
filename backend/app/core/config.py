"""Central application configuration via environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Causal Retention Intelligence API"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"

    # Database: PostgreSQL by default (override with TEST_DATABASE_URL / DATABASE_URL)
    database_url: str = "postgresql+psycopg2://padmanaban@localhost:5432/churn_uplift"

    # Paths
    raw_dataset_path: str = str(PROJECT_ROOT / "data" / "churn_uplift_anonymized (1).csv")
    processed_dir: str = str(BACKEND_ROOT / "artifacts" / "processed")
    models_dir: str = str(BACKEND_ROOT / "artifacts" / "models")
    reports_dir: str = str(BACKEND_ROOT / "artifacts" / "reports")

    # CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5180,http://127.0.0.1:5180,http://localhost:3000"
    cors_origin_regex: str = r"https://.*\.vercel\.app"

    # Reproducibility & Causal defaults
    random_state: int = 42
    test_size: float = 0.20
    cv_folds: int = 5
    propensity_clip_min: float = 0.05
    propensity_clip_max: float = 0.95

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache()
def get_settings() -> Settings:
    return Settings()
