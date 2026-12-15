from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, select

from app.config import BASE_DIR
from app.database.connection import get_session
from app.models.entities import AdminUser, Prescription
from app.repositories.audit_repository import record_audit_event
from app.repositories.clinical_repository import get_admin_dashboard_metrics, get_prescription_by_id
from app.repositories.patient_repository import get_patient_by_id, list_patients_paginated
from app.utils.security import get_session_user, sanitize_text, verify_password


router = APIRouter(tags=["pages"])
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def _is_authenticated_admin(request: Request) -> bool:
    user = get_session_user(request)
    return bool(user and user["role"] == "admin")


@router.get("/")
def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@router.get("/register")
def register(request: Request, session: Session = Depends(get_session)):
    if not _is_authenticated_admin(request):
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
    if not _is_authenticated_admin(request):
        return RedirectResponse("/login", status_code=303)
    return templates.TemplateResponse("opd.html", {"request": request, "patient_id": patient_id})


@router.get("/result/{prescription_id}")
def result(request: Request, prescription_id: int, session: Session = Depends(get_session)):
    if not _is_authenticated_admin(request):
        return RedirectResponse("/login", status_code=303)
    prescription = get_prescription_by_id(session, prescription_id) if prescription_id >= 1 else None
    patient = get_patient_by_id(session, prescription.patient_id) if prescription else None
    pdf_download_url = (
        f"/api/prescriptions/{prescription.id}/download"
        if prescription and prescription.pdf_path
        else None
    )
    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "prescription": prescription,
            "patient": patient,
            "pdf_download_url": pdf_download_url,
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
    return RedirectResponse("/admin", status_code=303)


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
        },
    )
