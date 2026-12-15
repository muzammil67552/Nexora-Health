from sqlmodel import Session, func, select

from app.models.entities import Patient, Prescription


def get_patient_by_id(session: Session, patient_id: int) -> Patient | None:
    return session.get(Patient, patient_id)


def get_patient_by_phone(session: Session, phone: str) -> Patient | None:
    return session.exec(select(Patient).where(Patient.phone == phone)).first()


def patient_has_prescription(session: Session, patient_id: int) -> bool:
    return (
        session.exec(select(Prescription.id).where(Prescription.patient_id == patient_id)).first()
        is not None
    )


def list_patients_paginated(
    session: Session, *, limit: int = 20, offset: int = 0
) -> tuple[list[Patient], int]:
    total = session.exec(select(func.count(Patient.id))).one()
    items = session.exec(
        select(Patient).order_by(Patient.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return list(items), total


def search_patients_paginated(
    session: Session, query: str, *, limit: int = 20, offset: int = 0
) -> tuple[list[Patient], int]:
    like = f"%{query}%"
    condition = (Patient.name.ilike(like)) | (Patient.phone.ilike(like))
    total = session.exec(select(func.count(Patient.id)).where(condition)).one()
    items = session.exec(
        select(Patient).where(condition).order_by(Patient.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return list(items), total
