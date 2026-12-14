from sqlmodel import Session

from app.models.entities import Prescription, SymptomRecord
from app.models.schemas import SymptomCreate
from app.services.ai_service import predictor
from app.services.medical_service import get_medicine_plan, medicines_to_json, merge_precautions


def create_diagnosis(session: Session, payload: SymptomCreate) -> tuple[SymptomRecord, Prescription]:
    symptom = SymptomRecord(**payload.model_dump())
    session.add(symptom)
    session.commit()
    session.refresh(symptom)

    prediction = predictor.predict(payload.symptoms_text)
    medicines = get_medicine_plan(session, prediction["disease"])
    prescription = Prescription(
        patient_id=payload.patient_id,
        symptom_record_id=symptom.id,
        predicted_disease=prediction["disease"],
        confidence=prediction["confidence"],
        severity=prediction["severity"],
        medicines_json=medicines_to_json(medicines),
        precautions=merge_precautions(medicines),
    )
    session.add(prescription)
    session.commit()
    session.refresh(prescription)
    return symptom, prescription
