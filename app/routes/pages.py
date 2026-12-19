from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.ai_platform.guardrails import assess_clinical_safety
from app.config import BASE_DIR
from app.data_engineering.reporting import get_data_quality_summary
from app.database.connection import get_session
from app.models.entities import (
    AIModelVersion,
    AdminUser,
    DatasetSource,
    EvaluationReport,
    Prescription,
    TrainingExperiment,
)
from app.repositories.audit_repository import record_audit_event
from app.repositories.clinical_repository import (
    get_admin_dashboard_metrics,
    get_prescription_by_id,
    get_symptom_by_id,
)
from app.repositories.patient_repository import get_patient_by_id, list_patients_paginated
from app.services.medical_service import medicines_from_json
from app.utils.security import CLINICAL_ROLES, get_session_user, sanitize_text, verify_password


router = APIRouter(tags=["pages"])
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _is_authenticated_admin(request: Request) -> bool:
    user = get_session_user(request)
    return bool(user and user["role"] == "admin")


def _is_authenticated_clinical_staff(request: Request) -> bool:
    user = get_session_user(request)
    return bool(user and user["role"] in CLINICAL_ROLES)


@router.get("/")
def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@router.get("/register")
def register(request: Request, session: Session = Depends(get_session)):
    if not _is_authenticated_clinical_staff(request):
        return RedirectResponse("/login", status_code=303)
    patients, _ = list_patients_paginated(session, limit=25, offset=0)
    patient_ids = [p.id for p in patients if p.id is not None]
    diagnosed_patient_ids = (
        set(
            session.exec(
                select(Prescription.patient_id).where(Prescription.patient_id.in_(patient_ids))
            ).all()
        )
        if patient_ids
        else set()
    )
    patient_rows = [
        {
            "id": patient.id,
            "name": patient.name,
            "age": patient.age,
            "gender": patient.gender,
            "phone": patient.phone,
            "blood_group": patient.blood_group or "-",
            "existing_diseases": patient.existing_diseases or "-",
            "diagnosed": patient.id in diagnosed_patient_ids,
        }
        for patient in patients
    ]
    return templates.TemplateResponse("register.html", {"request": request, "patient_rows": patient_rows})


@router.get("/opd")
def opd(request: Request, patient_id: int | None = None):
    if not _is_authenticated_clinical_staff(request):
        return RedirectResponse("/login", status_code=303)
    return templates.TemplateResponse("opd.html", {"request": request, "patient_id": patient_id})


@router.get("/result/{prescription_id}")
def result(request: Request, prescription_id: int, session: Session = Depends(get_session)):
    if not _is_authenticated_clinical_staff(request):
        return RedirectResponse("/login", status_code=303)
    prescription = get_prescription_by_id(session, prescription_id) if prescription_id >= 1 else None
    patient = get_patient_by_id(session, prescription.patient_id) if prescription else None
    symptom = get_symptom_by_id(session, prescription.symptom_record_id) if prescription else None
    medicines = medicines_from_json(prescription.medicines_json) if prescription else []
    safety = (
        assess_clinical_safety(
            symptoms_text=symptom.symptoms_text if symptom else "",
            confidence=prescription.confidence,
            duration=symptom.duration if symptom else None,
            allergies=symptom.allergies if symptom else None,
        )
        if prescription
        else None
    )
    pdf_download_url = (
        f"/api/prescriptions/{prescription.id}/download"
        if prescription and prescription.pdf_path
        else None
    )
    user = get_session_user(request)
    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "prescription": prescription,
            "patient": patient,
            "symptom": symptom,
            "medicines": medicines,
            "safety": safety,
            "pdf_download_url": pdf_download_url,
            "user_role": user["role"] if user else "",
        },
    )


@router.get("/login")
def login_page(request: Request):
    return templates.TemplateResponse("login.html", {"request": request, "error": None})


@router.post("/login")
def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    session: Session = Depends(get_session),
):
    clean_username = sanitize_text(username)
    admin = session.exec(select(AdminUser).where(AdminUser.username == clean_username)).first()
    if not admin or not getattr(admin, "is_active", True) or not verify_password(password, admin.password_hash):
        record_audit_event(
            session,
            actor_username=clean_username or "unknown",
            actor_role="anonymous",
            action="admin.login",
            resource_type="admin_user",
            outcome="denied",
        )
        return templates.TemplateResponse(
            "login.html", {"request": request, "error": "Invalid credentials"}, status_code=401
        )
    role = getattr(admin, "role", "admin")
    request.session["admin"] = admin.username
    request.session["role"] = role
    record_audit_event(
        session,
        actor_username=admin.username,
        actor_role=role,
        action="admin.login",
        resource_type="admin_user",
        resource_id=admin.id,
    )
    target = "/admin" if role == "admin" else "/register"
    return RedirectResponse(target, status_code=303)


@router.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=303)


@router.get("/admin")
def dashboard(request: Request, session: Session = Depends(get_session)):
    if not _is_authenticated_admin(request):
        return RedirectResponse("/login", status_code=303)
    metrics = get_admin_dashboard_metrics(session, recent_limit=12)
    admin_users = session.exec(select(AdminUser).order_by(AdminUser.created_at.desc())).all()
    data_summary = get_data_quality_summary(session)
    dataset_sources = session.exec(
        select(DatasetSource).order_by(DatasetSource.imported_at.desc()).limit(10)
    ).all()
    model_versions = session.exec(
        select(AIModelVersion).order_by(AIModelVersion.created_at.desc()).limit(10)
    ).all()
    experiments = session.exec(
        select(TrainingExperiment).order_by(TrainingExperiment.created_at.desc()).limit(10)
    ).all()
    latest_evals: dict[int, EvaluationReport] = {}
    for mv in model_versions:
        if mv.id is not None:
            ev = session.exec(
                select(EvaluationReport)
                .where(EvaluationReport.model_version_id == mv.id)
                .order_by(EvaluationReport.created_at.desc())
                .limit(1)
            ).first()
            if ev:
                latest_evals[mv.id] = ev
    return templates.TemplateResponse(
        "admin.html",
        {
            "request": request,
            "total_patients": metrics["total_patients"],
            "total_prescriptions": metrics["total_prescriptions"],
            "total_admins": metrics["total_admins"],
            "disease_rows": metrics["diseases"],
            "recent_prescriptions": metrics["recent_prescriptions"],
            "recent_patients": metrics["recent_patients"][:8],
            "admin_users": admin_users,
            "data_summary": data_summary,
            "dataset_sources": dataset_sources,
            "model_versions": model_versions,
            "experiments": experiments,
            "latest_evals": latest_evals,
        },
    )
