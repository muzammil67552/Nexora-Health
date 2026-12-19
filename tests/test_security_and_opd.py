import pytest

from app.services.pdf_service import resolve_safe_prescription_path


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database"] == "connected"


def test_unauthenticated_endpoints_blocked(client):
    for path in ("/api/patients", "/api/admin/metrics", "/api/data/sources", "/api/mlops/models"):
        assert client.get(path).status_code == 401

    for page in ("/register", "/opd", "/admin"):
        resp = client.get(page, follow_redirects=False)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/login"


def test_invalid_login_rejected(client):
    resp = client.post("/api/admin/login", json={"username": "test_admin", "password": "wrong-password"})
    assert resp.status_code == 401


def test_clinician_role_permissions_and_opd_workflow(clinician_client):
    # Clinician cannot access admin-only metrics or MLOps
    assert clinician_client.get("/api/admin/metrics").status_code == 403
    assert clinician_client.get("/api/mlops/models").status_code == 403

    # Register patient
    p_resp = clinician_client.post(
        "/api/patients",
        json={
            "name": "Test Patient",
            "age": 34,
            "gender": "Female",
            "phone": "+923001112233",
            "blood_group": "O+",
        },
    )
    assert p_resp.status_code == 200
    patient_id = p_resp.json()["patient"]["id"]

    # Too-long pain field returns clean 422 instead of 500
    bad_diag = clinician_client.post(
        "/api/diagnosis",
        json={"patient_id": patient_id, "symptoms_text": "fever", "pain": "x" * 245},
    )
    assert bad_diag.status_code == 422

    # Valid diagnosis with red-flag symptom
    diag = clinician_client.post(
        "/api/diagnosis",
        json={"patient_id": patient_id, "symptoms_text": "severe chest pain and fever"},
    )
    assert diag.status_code == 200
    data = diag.json()
    assert data["prescription"]["severity"] == "High"
    prescription_id = data["prescription"]["id"]

    # Protected PDF download works for clinical staff
    pdf_resp = clinician_client.get(f"/api/prescriptions/{prescription_id}/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"

    # Clinician marks prescription reviewed
    rev_resp = clinician_client.post(
        f"/api/prescriptions/{prescription_id}/review",
        json={"status": "reviewed"},
    )
    assert rev_resp.status_code == 200
    assert rev_resp.json()["status"] == "reviewed"
    assert rev_resp.json()["reviewed_by"] == "test_clinician"


def test_pdf_path_traversal_blocked(test_env):
    with pytest.raises(ValueError):
        resolve_safe_prescription_path("../secret.pdf")
