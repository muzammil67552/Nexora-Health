from sqlmodel import Session, func, select

from app.models.entities import AdminUser, Patient, Prescription, SymptomRecord


def get_prescription_by_id(session: Session, prescription_id: int) -> Prescription | None:
    return session.get(Prescription, prescription_id)


def get_symptom_by_id(session: Session, symptom_id: int) -> SymptomRecord | None:
    return session.get(SymptomRecord, symptom_id)


def list_patient_prescriptions_paginated(
    session: Session, patient_id: int, *, limit: int = 20, offset: int = 0
) -> tuple[list[Prescription], int]:
    total = session.exec(
        select(func.count(Prescription.id)).where(Prescription.patient_id == patient_id)
    ).one()
    items = session.exec(
        select(Prescription)
        .where(Prescription.patient_id == patient_id)
        .order_by(Prescription.created_at.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return list(items), total


def get_latest_patient_prescription(session: Session, patient_id: int) -> Prescription | None:
    return session.exec(
        select(Prescription)
        .where(Prescription.patient_id == patient_id)
        .order_by(Prescription.created_at.desc())
        .limit(1)
    ).first()


def get_admin_dashboard_metrics(session: Session, *, recent_limit: int = 10) -> dict:
    total_patients = session.exec(select(func.count(Patient.id))).one()
    total_prescriptions = session.exec(select(func.count(Prescription.id))).one()
    total_admins = session.exec(select(func.count(AdminUser.id))).one()
    diseases = session.exec(
        select(Prescription.predicted_disease, func.count(Prescription.id))
        .group_by(Prescription.predicted_disease)
        .order_by(func.count(Prescription.id).desc())
    ).all()
    recent_prescriptions = session.exec(
        select(Prescription, Patient)
        .join(Patient, Prescription.patient_id == Patient.id)
        .order_by(Prescription.created_at.desc())
        .limit(recent_limit)
    ).all()
    recent_patients = session.exec(
        select(Patient).order_by(Patient.created_at.desc()).limit(recent_limit)
    ).all()
    return {
        "total_patients": total_patients,
        "total_prescriptions": total_prescriptions,
        "total_admins": total_admins,
        "diseases": diseases,
        "recent_prescriptions": recent_prescriptions,
        "recent_patients": recent_patients,
    }
