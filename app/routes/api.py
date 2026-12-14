import logging

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import RedirectResponse
from sqlmodel import Session, func, select

from app.controllers.opd_controller import create_diagnosis
from app.database.connection import get_session
from app.models.entities import AdminUser, Patient, Prescription, SymptomRecord
from app.models.schemas import LoginRequest, PatientCreate, SymptomCreate
from app.services.medical_service import medicines_from_json
from app.services.pdf_service import generate_patient_report_pdf, generate_prescription_pdf
from app.services.vision_service import camera_screening_status
from app.services.voice_service import speech_to_text_ready
from app.utils.security import sanitize_text, verify_password


router = APIRouter(prefix="/api", tags=["api"])
logger = logging.getLogger(__name__)


@router.post("/patients")
def register_patient(payload: PatientCreate, session: Session = Depends(get_session)):
    existing = session.exec(select(Patient).where(Patient.phone == payload.phone)).first()
    if existing:
        diagnosed = session.exec(select(Prescription.id).where(Prescription.patient_id == existing.id)).first() is not None
        return {"patient": existing, "duplicate": True, "diagnosed": diagnosed}
    data = payload.model_dump()
    for key in ["name", "gender", "phone", "existing_diseases", "blood_group"]:
        data[key] = sanitize_text(data.get(key))
    patient = Patient(**data)
    session.add(patient)
    session.commit()
    session.refresh(patient)
    return {"patient": patient, "duplicate": False, "diagnosed": False}


@router.post("/diagnosis")
def submit_symptoms(raw_payload: dict = Body(...), session: Session = Depends(get_session)):
    payload = _normalize_symptom_payload(raw_payload)
    patient = session.get(Patient, payload.patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    clean_payload = payload.model_copy(
        update={
            "symptoms_text": sanitize_text(payload.symptoms_text),
            "duration": sanitize_text(payload.duration),
            "pain": sanitize_text(payload.pain),
            "allergies": sanitize_text(payload.allergies),
            "previous_history": sanitize_text(payload.previous_history),
        }
    )
    try:
        symptom, prescription = create_diagnosis(session, clean_payload)
    except Exception as exc:
        logger.exception("Diagnosis creation failed for patient_id=%s", payload.patient_id)
        raise HTTPException(status_code=500, detail=f"Diagnosis engine failed: {exc}") from exc

    try:
        prescription.pdf_path = generate_prescription_pdf(patient, symptom, prescription)
        session.add(prescription)
        session.commit()
        session.refresh(prescription)
    except Exception as exc:
        logger.exception("Prescription PDF generation failed for prescription_id=%s", prescription.id)
        prescription.pdf_path = ""
        session.add(prescription)
        session.commit()
        session.refresh(prescription)
    return _prescription_response(patient, symptom, prescription)


def _normalize_symptom_payload(raw_payload: dict) -> SymptomCreate:
    try:
        patient_id = int(raw_payload.get("patient_id") or 0)
    except (TypeError, ValueError):
        patient_id = 0

    symptoms_text = sanitize_text(raw_payload.get("symptoms_text"))
    if patient_id < 1:
        raise HTTPException(status_code=400, detail="Valid patient ID is required")
    if len(symptoms_text) < 2:
        raise HTTPException(status_code=400, detail="Symptoms are required before diagnosis")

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


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes", "on"}
    return bool(value)


@router.get("/prescriptions/{prescription_id}")
def get_prescription(prescription_id: int, session: Session = Depends(get_session)):
    prescription = session.get(Prescription, prescription_id)
    if not prescription:
        raise HTTPException(status_code=404, detail="Prescription not found")
    patient = session.get(Patient, prescription.patient_id)
    symptom = session.get(SymptomRecord, prescription.symptom_record_id)
    return _prescription_response(patient, symptom, prescription)


@router.get("/patients/{patient_id}/history")
def patient_history(patient_id: int, session: Session = Depends(get_session)):
    patient = session.get(Patient, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    prescriptions = session.exec(
        select(Prescription).where(Prescription.patient_id == patient_id).order_by(Prescription.created_at.desc())
    ).all()
    return {"patient": patient, "prescriptions": prescriptions}


@router.get("/patients/{patient_id}/download")
def download_patient_report(patient_id: int, session: Session = Depends(get_session)):
    patient = session.get(Patient, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    latest_prescription = session.exec(
        select(Prescription)
        .where(Prescription.patient_id == patient_id)
        .order_by(Prescription.created_at.desc())
        .limit(1)
    ).first()
    latest_symptom = session.get(SymptomRecord, latest_prescription.symptom_record_id) if latest_prescription else None
    report_path = generate_patient_report_pdf(patient, latest_symptom, latest_prescription)
    return RedirectResponse(report_path)


@router.get("/patients/search/{query}")
def search_patients(query: str, session: Session = Depends(get_session)):
    like = f"%{query}%"
    patients = session.exec(select(Patient).where((Patient.name.like(like)) | (Patient.phone.like(like))).limit(20)).all()
    return {"patients": patients}


@router.post("/admin/login")
def admin_login(payload: LoginRequest, session: Session = Depends(get_session)):
    admin = session.exec(select(AdminUser).where(AdminUser.username == payload.username)).first()
    if not admin or not verify_password(payload.password, admin.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"ok": True, "username": admin.username}


@router.get("/admin/metrics")
def admin_metrics(session: Session = Depends(get_session)):
    total_patients = session.exec(select(func.count(Patient.id))).one()
    total_prescriptions = session.exec(select(func.count(Prescription.id))).one()
    total_admins = session.exec(select(func.count(AdminUser.id))).one()
    diseases = session.exec(
        select(Prescription.predicted_disease, func.count(Prescription.id))
        .group_by(Prescription.predicted_disease)
        .order_by(func.count(Prescription.id).desc())
    ).all()
    recent = session.exec(
        select(Prescription, Patient)
        .join(Patient, Prescription.patient_id == Patient.id)
        .order_by(Prescription.created_at.desc())
        .limit(10)
    ).all()
    recent_patients = session.exec(select(Patient).order_by(Patient.created_at.desc()).limit(10)).all()
    return {
        "total_patients": total_patients,
        "total_prescriptions": total_prescriptions,
        "total_admins": total_admins,
        "diseases": [{"name": name, "count": count} for name, count in diseases],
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
            for prescription, patient in recent
        ],
        "recent_patients": recent_patients,
    }


@router.get("/voice/status")
def voice_status():
    return speech_to_text_ready()


@router.get("/camera/status")
def camera_status():
    return camera_screening_status()


def _prescription_response(patient: Patient, symptom: SymptomRecord, prescription: Prescription):
    return {
        "patient": patient,
        "symptom": symptom,
        "prescription": prescription,
        "medicines": medicines_from_json(prescription.medicines_json),
    }
