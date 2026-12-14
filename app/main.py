from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from sqlmodel import Session

from app.config import BASE_DIR, get_settings
from app.database.connection import create_db_and_tables, engine
from app.routes import api, pages
from app.utils.seed import seed_initial_data


settings = get_settings()
app = FastAPI(title=settings.app_name, version="1.0.0")
app.add_middleware(SessionMiddleware, secret_key=settings.secret_key, session_cookie=settings.session_cookie_name)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.include_router(pages.router)
app.include_router(api.router)


@app.on_event("startup")
def on_startup() -> None:
    create_db_and_tables()
    with Session(engine) as session:
        seed_initial_data(session)


@app.get("/health")
def health_check():
    return {"status": "healthy", "app": settings.app_name}
