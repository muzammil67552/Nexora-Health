import time

from sqlmodel import Session

from app.models.entities import AIInferenceRecord, Prescription, SymptomRecord
from app.models.schemas import SymptomCreate
from app.services.ai_service import predictor
from app.services.medical_service import get_medicine_plan, medicines_to_json, merge_precautions


def create_diagnosis(session: Session, payload: SymptomCreate) -> tuple[SymptomRecord, Prescription]:
    """Persist symptom record, run AI prediction, and create prescription + inference record atomically."""
    symptom = SymptomRecord(**payload.model_dump())
    try:
        session.add(symptom)
        session.flush()

        started = time.perf_counter()
        prediction = predictor.predict(
            payload.symptoms_text,
            duration=payload.duration,
            allergies=payload.allergies,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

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
        session.flush()

        inference_record = AIInferenceRecord(
            prescription_id=prescription.id,
            model_version_id=prediction.get("model_version_id"),
            model_name=prediction["model_name"],
            predicted_disease=prediction["disease"],
            confidence=prediction["confidence"],
            severity=prediction["severity"],
            latency_ms=latency_ms,
            is_fallback=bool(prediction.get("is_fallback", False)),
            inference_status="fallback" if prediction.get("is_fallback") else "success",
        )
        session.add(inference_record)

        session.commit()
        session.refresh(symptom)
        session.refresh(prescription)
        return symptom, prescription
    except Exception:
        session.rollback()
        raise
