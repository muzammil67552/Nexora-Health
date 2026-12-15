import logging

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, SQLModel, create_engine

from app.config import get_settings


logger = logging.getLogger(__name__)
settings = get_settings()


def _build_engine():
    if settings.is_sqlite:
        return create_engine(
            settings.database_url,
            echo=False,
            connect_args={"check_same_thread": False},
        )
    return create_engine(
        settings.database_url,
        echo=False,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
    )


engine = _build_engine()


def create_db_and_tables() -> None:
    """Create tables directly (used in local dev/testing when AUTO_CREATE_TABLES=true)."""
    from app.models import entities  # noqa: F401

    SQLModel.metadata.create_all(engine)


def check_database_connection() -> bool:
    """Verify database connectivity without exposing connection details."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        logger.error("Database connectivity check failed.")
        return False


def get_session():
    with Session(engine) as session:
        yield session
