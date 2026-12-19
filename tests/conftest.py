"""Isolated pytest fixtures using a temporary SQLite database and temporary storage."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session


@pytest.fixture(scope="session")
def test_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("nexora_test_env")
    db_path = root / "test_ai_opd.db"
    os.environ["APP_ENV"] = "testing"
    os.environ["SECRET_KEY"] = "test-secret-key-at-least-32-characters-long"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    os.environ["AUTO_CREATE_TABLES"] = "true"
    os.environ["SESSION_HTTPS_ONLY"] = "false"
    os.environ["DEFAULT_ADMIN_USERNAME"] = "test_admin"
    os.environ["DEFAULT_ADMIN_PASSWORD"] = "TestAdminPass123!"

    from app.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()
    settings.prescriptions_dir = root / "storage" / "prescriptions"
    settings.datasets_storage_dir = root / "storage" / "datasets"
    settings.ai_storage_dir = root / "storage" / "ai"
    settings.prescriptions_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("raw", "intermediate", "validated", "releases", "quarantine", "reports", "annotations"):
        (settings.datasets_storage_dir / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("artifacts", "checkpoints", "experiments", "evaluations"):
        (settings.ai_storage_dir / sub).mkdir(parents=True, exist_ok=True)
    return settings


@pytest.fixture()
def client(test_env):
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def admin_client(test_env):
    from app.main import app

    with TestClient(app) as c:
        resp = c.post(
            "/api/admin/login",
            json={"username": "test_admin", "password": "TestAdminPass123!"},
        )
        assert resp.status_code == 200
        yield c


@pytest.fixture()
def clinician_client(test_env, admin_client):
    from app.main import app

    admin_client.post(
        "/api/admin/users",
        json={"username": "test_clinician", "password": "ClinicianPass123!", "role": "clinician"},
    )
    with TestClient(app) as c:
        resp = c.post(
            "/api/admin/login",
            json={"username": "test_clinician", "password": "ClinicianPass123!"},
        )
        assert resp.status_code == 200
        yield c


@pytest.fixture()
def db_session(test_env):
    from app.database.connection import engine

    with Session(engine) as session:
        yield session
