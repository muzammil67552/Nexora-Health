from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

INSECURE_SECRET_VALUES = {
    "",
    "12345",
    "secret",
    "changeme",
    "change-this-secret-in-production",
    "your-long-random-secret",
    "replace-with-a-long-random-secret-at-least-32-characters",
}

INSECURE_ADMIN_PASSWORDS = {
    "admin",
    "admin123",
    "password",
    "123456",
    "12345678",
    "changeme",
}


class Settings(BaseSettings):
    app_name: str = "Nexora Health - AI OPD Assistant"
    app_env: str = "development"
    secret_key: str = ""
    session_cookie_name: str = "nexora_opd_session"
    session_https_only: bool = False
    session_max_age: int = 28800
    database_url: str = f"sqlite:///{BASE_DIR / 'database' / 'ai_opd.db'}"
    auto_create_tables: bool = True
    db_pool_size: int = 5
    db_max_overflow: int = 10
    default_admin_username: str = ""
    default_admin_password: str = ""
    model_path: Path = BASE_DIR / "ai_models" / "disease_model.joblib"
    encoder_path: Path = BASE_DIR / "ai_models" / "label_encoder.joblib"
    vectorizer_path: Path = BASE_DIR / "ai_models" / "symptom_vectorizer.joblib"
    prescriptions_dir: Path = BASE_DIR / "storage" / "prescriptions"
    datasets_storage_dir: Path = BASE_DIR / "storage" / "datasets"
    ai_storage_dir: Path = BASE_DIR / "storage" / "ai"
    ai_device: str = "cpu"
    ai_strict_checksum_verification: bool = True
    data_pipeline_version: str = "1.0.0"
    cleaning_config_version: str = "1.0.0"

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("app_env")
    @classmethod
    def validate_app_env(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"development", "testing", "staging", "production"}:
            raise ValueError("APP_ENV must be one of: development, testing, staging, production")
        return normalized

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("DATABASE_URL must not be empty.")
        if cleaned.startswith("postgres://"):
            cleaned = cleaned.replace("postgres://", "postgresql+pg8000://", 1)
        elif cleaned.startswith("postgresql://"):
            cleaned = cleaned.replace("postgresql://", "postgresql+pg8000://", 1)
        elif cleaned.startswith("postgresql+psycopg://"):
            cleaned = cleaned.replace("postgresql+psycopg://", "postgresql+pg8000://", 1)
        return cleaned

    @field_validator("secret_key")
    @classmethod
    def validate_secret_key(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned.lower() in INSECURE_SECRET_VALUES or len(cleaned) < 32:
            raise ValueError(
                "SECRET_KEY must be set in environment/.env to a strong random value of at least 32 characters."
            )
        return cleaned

    @field_validator("default_admin_password")
    @classmethod
    def validate_admin_password(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            return ""
        if cleaned.lower() in INSECURE_ADMIN_PASSWORDS or len(cleaned) < 10:
            raise ValueError(
                "DEFAULT_ADMIN_PASSWORD must be at least 10 characters and not a common default password."
            )
        return cleaned

    @field_validator("ai_device")
    @classmethod
    def validate_ai_device(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"cpu", "cuda", "auto"}:
            raise ValueError("AI_DEVICE must be one of: cpu, cuda, auto")
        return normalized

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def is_postgresql(self) -> bool:
        return self.database_url.startswith("postgresql")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.app_env == "production":
        if not settings.session_https_only:
            raise ValueError("SESSION_HTTPS_ONLY must be true when APP_ENV=production.")
        if not settings.is_postgresql:
            raise ValueError("APP_ENV=production requires a PostgreSQL DATABASE_URL.")
    settings.prescriptions_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("raw", "intermediate", "validated", "releases", "quarantine", "reports", "annotations"):
        (settings.datasets_storage_dir / subdir).mkdir(parents=True, exist_ok=True)
    for subdir in ("artifacts", "checkpoints", "experiments", "evaluations"):
        (settings.ai_storage_dir / subdir).mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "database").mkdir(exist_ok=True)
    (BASE_DIR / "ai_models").mkdir(exist_ok=True)
    return settings
