import json

from sqlmodel import Session, select

from app.models.entities import Medicine


DEFAULT_MEDICINE = {
    "name": "Consult physician before medication",
    "dosage": "As advised by a licensed clinician",
    "precautions": "Stay hydrated, monitor symptoms, and seek urgent care if symptoms worsen.",
    "diet": "Light balanced meals, fluids, and adequate rest.",
}


def get_medicine_plan(session: Session, disease: str) -> list[dict[str, str]]:
    rows = session.exec(select(Medicine).where(Medicine.disease == disease)).all()
    if not rows:
        return [DEFAULT_MEDICINE]
    return [
        {
            "name": row.name,
            "dosage": row.dosage,
            "precautions": row.precautions,
            "diet": row.diet,
        }
        for row in rows
    ]


def merge_precautions(medicines: list[dict[str, str]]) -> str:
    return " ".join(sorted({item["precautions"] for item in medicines}))


def medicines_to_json(medicines: list[dict[str, str]]) -> str:
    return json.dumps(medicines, ensure_ascii=True)


def medicines_from_json(value: str) -> list[dict[str, str]]:
    return json.loads(value)
