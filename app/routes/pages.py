from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import Session, func, select

from app.config import BASE_DIR
from app.database.connection import get_session
from app.models.entities import AdminUser, Patient, Prescription
from app.utils.security import verify_password


router = APIRouter(tags=["pages"])
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@router.get("/")
def home(request: Request):
    return templates.TemplateResponse("home.html", {"request": request})


@router.get("/register")
def register(request: Request, session: Session = Depends(get_session)):
    patients = session.exec(select(Patient).order_by(Patient.created_at.desc()).limit(25)).all()
    diagnosed_patient_ids = set(session.exec(select(Prescription.patient_id)).all())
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
    return templates.TemplateResponse("opd.html", {"request": request, "patient_id": patient_id})


@router.get("/result/{prescription_id}")
def result(request: Request, prescription_id: int, session: Session = Depends(get_session)):
    prescription = session.get(Prescription, prescription_id)
    patient = session.get(Patient, prescription.patient_id) if prescription else None
    return templates.TemplateResponse("result.html", {"request": request, "prescription": prescription, "patient": patient})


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
    admin = session.exec(select(AdminUser).where(AdminUser.username == username)).first()
    if not admin or not verify_password(password, admin.password_hash):
        return templates.TemplateResponse("login.html", {"request": request, "error": "Invalid credentials"}, status_code=401)
    request.session["admin"] = username
    return RedirectResponse("/admin", status_code=303)


@router.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/", status_code=303)


@router.get("/admin")
def dashboard(request: Request, session: Session = Depends(get_session)):
    if not request.session.get("admin"):
        return RedirectResponse("/login", status_code=303)
    total_patients = session.exec(select(func.count(Patient.id))).one()
    total_prescriptions = session.exec(select(func.count(Prescription.id))).one()
    total_admins = session.exec(select(func.count(AdminUser.id))).one()
    disease_rows = session.exec(
        select(Prescription.predicted_disease, func.count(Prescription.id)).group_by(Prescription.predicted_disease)
    ).all()
    recent_prescriptions = session.exec(
        select(Prescription, Patient)
        .join(Patient, Prescription.patient_id == Patient.id)
        .order_by(Prescription.created_at.desc())
        .limit(12)
    ).all()
    recent_patients = session.exec(select(Patient).order_by(Patient.created_at.desc()).limit(8)).all()
    admin_users = session.exec(select(AdminUser).order_by(AdminUser.created_at.desc())).all()
    return templates.TemplateResponse(
        "admin.html",
        {
            "request": request,
            "total_patients": total_patients,
            "total_prescriptions": total_prescriptions,
            "total_admins": total_admins,
            "disease_rows": disease_rows,
            "recent_prescriptions": recent_prescriptions,
            "recent_patients": recent_patients,
            "admin_users": admin_users,
        },
    )
