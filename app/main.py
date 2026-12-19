from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from sqlmodel import Session
from starlette.middleware.sessions import SessionMiddleware

from app.config import BASE_DIR, get_settings
from app.database.connection import check_database_connection, create_db_and_tables, engine
from app.routes import api, data_api, mlops_api, pages
from app.services.ai_service import predictor
from app.utils.seed import seed_initial_data


settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if getattr(settings, "auto_create_tables", True) and settings.is_sqlite:
        create_db_and_tables()
    with Session(engine) as session:
        seed_initial_data(session)
        try:
            predictor.reload_from_registry(session)
        except Exception:
            pass
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.1.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.app_env != "production" else None,
    redoc_url="/redoc" if settings.app_env != "production" else None,
)
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.secret_key,
    session_cookie=settings.session_cookie_name,
    max_age=settings.session_max_age,
    same_site="lax",
    https_only=settings.session_https_only,
)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.include_router(pages.router)
app.include_router(api.router)
app.include_router(data_api.router)
app.include_router(mlops_api.router)


@app.get("/health")
def health_check():
    db_ok = check_database_connection()
    return {
        "status": "healthy" if db_ok else "degraded",
        "app": settings.app_name,
        "database": "connected" if db_ok else "unavailable",
    }
