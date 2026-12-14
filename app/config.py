from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    app_name: str = "AI OPD Assistant"
    secret_key: str = "change-this-secret-in-production"
    session_cookie_name: str = "ai_opd_session"
    database_url: str = f"sqlite:///{BASE_DIR / 'database' / 'ai_opd.db'}"
    default_admin_username: str = "admin"
    default_admin_password: str = "admin123"
    model_path: Path = BASE_DIR / "ai_models" / "disease_model.joblib"
    encoder_path: Path = BASE_DIR / "ai_models" / "label_encoder.joblib"
    vectorizer_path: Path = BASE_DIR / "ai_models" / "symptom_vectorizer.joblib"
    prescriptions_dir: Path = BASE_DIR / "static" / "prescriptions"

    class Config:
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.prescriptions_dir.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "database").mkdir(exist_ok=True)
    (BASE_DIR / "ai_models").mkdir(exist_ok=True)
    return settings
