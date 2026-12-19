import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlmodel import Session, select

from app.controllers.opd_controller import create_diagnosis
from app.database.connection import get_session
from app.models.entities import AdminUser, Patient, Prescription
from app.models.schemas import (
    LoginRequest,
    LoginResponse,
    PaginatedPatientsResponse,
    PatientCreate,
    PatientHistoryResponse,
    PatientRead,
    PatientRegistrationResponse,
    PrescriptionDetailResponse,
    PrescriptionRead,
    PrescriptionReviewRequest,
    StaffUserCreate,
    StaffUserRead,
    SymptomCreate,
    SymptomRead,
)
from app.repositories.audit_repository import record_audit_event
from app.repositories.clinical_repository import (
    get_admin_dashboard_metrics,
    get_latest_patient_prescription,
    get_prescription_by_id,
    get_symptom_by_id,
    list_patient_prescriptions_paginated,
)
from app.repositories.patient_repository import (
    get_patient_by_id,
    get_patient_by_phone,
    list_patients_paginated,
    patient_has_prescription,
    search_patients_paginated,
)
from app.services.medical_service import medicines_from_json
from app.services.pdf_service import (
    generate_patient_report_pdf,
    generate_prescription_pdf,
    resolve_safe_prescription_path,
)
from app.services.vision_service import camera_screening_status
from app.services.voice_service import speech_to_text_ready
from app.utils.security import (
    hash_password,
    require_admin_api,
    require_clinical_staff_api,
    sanitize_text,
    verify_password,
)


router = APIRouter(prefix="/api", tags=["api"])
logger = logging.getLogger(__name__)


@router.get("/patients", response_model=PaginatedPatientsResponse)
def list_patients(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    items, total = list_patients_paginated(session, limit=limit, offset=offset)
    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="patient.list",
        resource_type="patient",
    )
    return PaginatedPatientsResponse(
        items=[PatientRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("/patients", response_model=PatientRegistrationResponse)
def register_patient(
    payload: PatientCreate,
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    clean_phone = sanitize_text(payload.phone)
    existing = get_patient_by_phone(session, clean_phone)
    if existing:
        diagnosed = patient_has_prescription(session, existing.id)
        return PatientRegistrationResponse(
            patient=PatientRead.model_validate(existing),
            duplicate=True,
            diagnosed=diagnosed,
        )

    data = payload.model_dump()
    for key in ["name", "gender", "phone", "existing_diseases", "blood_group"]:
        data[key] = sanitize_text(data.get(key))

    patient = Patient(**data)
    try:
        session.add(patient)
        session.commit()
        session.refresh(patient)
    except Exception:
        session.rollback()
        logger.exception("Failed to register patient.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to register patient at this time.",
        )

    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="patient.create",
        resource_type="patient",
        resource_id=patient.id,
    )
    return PatientRegistrationResponse(
        patient=PatientRead.model_validate(patient),
        duplicate=False,
        diagnosed=False,
    )


@router.post("/diagnosis", response_model=PrescriptionDetailResponse)
def submit_symptoms(
    raw_payload: dict = Body(...),
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    payload = _normalize_symptom_payload(raw_payload)
    patient = get_patient_by_id(session, payload.patient_id)
    if not patient:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found")

    try:
        symptom, prescription = create_diagnosis(session, payload)
    except Exception:
        logger.exception("Diagnosis creation failed for patient_id=%s", payload.patient_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to complete diagnosis. Please try again.",
        )

    try:
        prescription.pdf_path = generate_prescription_pdf(patient, symptom, prescription)
        session.add(prescription)
        session.commit()
        session.refresh(prescription)
    except Exception:
        session.rollback()
        logger.exception("Prescription PDF generation failed for prescription_id=%s", prescription.id)
        prescription.pdf_path = ""
        session.add(prescription)
        session.commit()
        session.refresh(prescription)

    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="diagnosis.create",
        resource_type="prescription",
        resource_id=prescription.id,
    )
    return _prescription_response(patient, symptom, prescription)


def _normalize_symptom_payload(raw_payload: dict) -> SymptomCreate:
    try:
        patient_id = int(raw_payload.get("patient_id") or 0)
    except (TypeError, ValueError):
        patient_id = 0

    symptoms_text = sanitize_text(raw_payload.get("symptoms_text"))
    if patient_id < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Valid patient ID is required")
    if len(symptoms_text) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Symptoms are required before diagnosis",
        )

    try:
        return SymptomCreate(
            patient_id=patient_id,
            symptoms_text=symptoms_text,
            duration=sanitize_text(raw_payload.get("duration")),
            fever=_to_bool(raw_payload.get("fever")),
            cough=_to_bool(raw_payload.get("cough")),
            pain=sanitize_text(raw_payload.get("pain")),
            allergies=sanitize_text(raw_payload.get("allergies")),
            previous_history=sanitize_text(raw_payload.get("previous_history")),
        )
    except ValidationError as exc:
        first_err = exc.errors()[0]
        field = ".".join(str(loc) for loc in first_err.get("loc", []))
        msg = first_err.get("msg", "Invalid input")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{field}: {msg}" if field else msg,
        ) from exc


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes", "on"}
    return bool(value)


@router.get("/prescriptions/{prescription_id}", response_model=PrescriptionDetailResponse)
def get_prescription(
    prescription_id: int,
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    if prescription_id < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid prescription ID")
    prescription = get_prescription_by_id(session, prescription_id)
    if not prescription:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prescription not found")
    patient = get_patient_by_id(session, prescription.patient_id)
    symptom = get_symptom_by_id(session, prescription.symptom_record_id)
    if not patient or not symptom:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Associated clinical record not found")

    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="prescription.view",
        resource_type="prescription",
        resource_id=prescription.id,
    )
    return _prescription_response(patient, symptom, prescription)


@router.post("/prescriptions/{prescription_id}/review", response_model=PrescriptionRead)
def review_prescription(
    prescription_id: int,
    payload: PrescriptionReviewRequest,
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    if prescription_id < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid prescription ID")
    prescription = get_prescription_by_id(session, prescription_id)
    if not prescription:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prescription not found")

    now = datetime.now(timezone.utc)
    prescription.status = payload.status
    prescription.reviewed_by = staff["username"]
    prescription.reviewed_at = now
    prescription.updated_at = now
    session.add(prescription)
    session.commit()
    session.refresh(prescription)

    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="prescription.review",
        resource_type="prescription",
        resource_id=prescription.id,
    )
    return PrescriptionRead.model_validate(prescription)


@router.get("/prescriptions/{prescription_id}/download")
def download_prescription_pdf(
    prescription_id: int,
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    if prescription_id < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid prescription ID")
    prescription = get_prescription_by_id(session, prescription_id)
    if not prescription:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prescription not found")

    filename = f"prescription_{prescription.id}_{prescription.patient_id}.pdf"
    try:
        pdf_file = resolve_safe_prescription_path(filename)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document reference")

    if not pdf_file.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Prescription PDF not found")

    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="prescription.download",
        resource_type="prescription",
        resource_id=prescription.id,
    )
    return FileResponse(path=str(pdf_file), media_type="application/pdf", filename=pdf_file.name)


@router.get("/patients/{patient_id}/history", response_model=PatientHistoryResponse)
def patient_history(
    patient_id: int,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    if patient_id < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid patient ID")
    patient = get_patient_by_id(session, patient_id)
    if not patient:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found")
    prescriptions, total = list_patient_prescriptions_paginated(
        session, patient_id, limit=limit, offset=offset
    )
    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="patient.history.view",
        resource_type="patient",
        resource_id=patient_id,
    )
    return PatientHistoryResponse(
        patient=PatientRead.model_validate(patient),
        prescriptions=[PrescriptionRead.model_validate(item) for item in prescriptions],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/patients/{patient_id}/download")
def download_patient_report(
    patient_id: int,
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    if patient_id < 1:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid patient ID")
    patient = get_patient_by_id(session, patient_id)
    if not patient:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Patient not found")

    latest_prescription = get_latest_patient_prescription(session, patient_id)
    latest_symptom = (
        get_symptom_by_id(session, latest_prescription.symptom_record_id) if latest_prescription else None
    )
    try:
        report_path = generate_patient_report_pdf(patient, latest_symptom, latest_prescription)
    except Exception:
        logger.exception("Patient report PDF generation failed for patient_id=%s", patient_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to generate patient report.",
        )

    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="patient.report.download",
        resource_type="patient",
        resource_id=patient_id,
    )
    return FileResponse(path=str(report_path), media_type="application/pdf", filename=report_path.name)


@router.get("/patients/search/{query}", response_model=PaginatedPatientsResponse)
def search_patients(
    query: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    clean_query = sanitize_text(query)
    if not clean_query:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Search query is required")
    items, total = search_patients_paginated(session, clean_query, limit=limit, offset=offset)
    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="patient.search",
        resource_type="patient",
    )
    return PaginatedPatientsResponse(
        items=[PatientRead.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("/admin/login", response_model=LoginResponse)
def admin_login(
    request: Request,
    payload: LoginRequest,
    session: Session = Depends(get_session),
):
    username = sanitize_text(payload.username)
    admin = session.exec(select(AdminUser).where(AdminUser.username == username)).first()
    if not admin or not getattr(admin, "is_active", True) or not verify_password(payload.password, admin.password_hash):
        record_audit_event(
            session,
            actor_username=username or "unknown",
            actor_role="anonymous",
            action="admin.login",
            resource_type="admin_user",
            outcome="denied",
        )
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")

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
    return LoginResponse(ok=True, username=admin.username, role=role)


@router.post("/admin/logout")
def admin_logout(request: Request):
    request.session.clear()
    return {"ok": True}


@router.post("/admin/users", response_model=StaffUserRead, status_code=status.HTTP_201_CREATED)
def create_staff_user(
    payload: StaffUserCreate,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    clean_username = sanitize_text(payload.username)
    existing = session.exec(select(AdminUser).where(AdminUser.username == clean_username)).first()
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists.")

    user = AdminUser(
        username=clean_username,
        password_hash=hash_password(payload.password),
        role=payload.role,
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="admin.user.create",
        resource_type="admin_user",
        resource_id=user.id,
    )
    return StaffUserRead.model_validate(user)


@router.get("/admin/metrics")
def admin_metrics(
    limit: int = Query(default=10, ge=1, le=50),
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    metrics = get_admin_dashboard_metrics(session, recent_limit=limit)
    return {
        "total_patients": metrics["total_patients"],
        "total_prescriptions": metrics["total_prescriptions"],
        "total_admins": metrics["total_admins"],
        "diseases": [{"name": name, "count": count} for name, count in metrics["diseases"]],
        "recent_prescriptions": [
            {
                "id": prescription.id,
                "patient_id": patient.id,
                "patient_name": patient.name,
                "predicted_disease": prescription.predicted_disease,
                "severity": prescription.severity,
                "confidence": prescription.confidence,
                "created_at": prescription.created_at,
            }
            for prescription, patient in metrics["recent_prescriptions"]
        ],
        "recent_patients": [PatientRead.model_validate(item) for item in metrics["recent_patients"]],
    }


@router.get("/voice/status")
def voice_status():
    return speech_to_text_ready()


@router.get("/camera/status")
def camera_status():
    return camera_screening_status()


def _prescription_response(
    patient: Patient, symptom: SymptomRecord, prescription: Prescription
) -> PrescriptionDetailResponse:
    return PrescriptionDetailResponse(
        patient=PatientRead.model_validate(patient),
        symptom=SymptomRead.model_validate(symptom),
        prescription=PrescriptionRead.model_validate(prescription),
        medicines=medicines_from_json(prescription.medicines_json),
    )
