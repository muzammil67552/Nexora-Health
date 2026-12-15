from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Text, UniqueConstraint
from sqlmodel import Field, Relationship, SQLModel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Patient(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True, max_length=120)
    age: int
    gender: str = Field(max_length=30)
    weight: Optional[float] = None
    height: Optional[float] = None
    phone: str = Field(index=True, unique=True, max_length=30)
    existing_diseases: Optional[str] = Field(default=None, max_length=500)
    blood_group: Optional[str] = Field(default=None, max_length=10)
    status: str = Field(default="active", index=True, max_length=30)
    created_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime = Field(default_factory=utcnow)

    symptom_records: list["SymptomRecord"] = Relationship(back_populates="patient")
    prescriptions: list["Prescription"] = Relationship(back_populates="patient")


class SymptomRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    symptoms_text: str = Field(max_length=2000)
    duration: Optional[str] = Field(default=None, max_length=120)
    fever: bool = False
    cough: bool = False
    pain: Optional[str] = Field(default=None, max_length=240)
    allergies: Optional[str] = Field(default=None, max_length=240)
    previous_history: Optional[str] = Field(default=None, max_length=500)
    created_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime = Field(default_factory=utcnow)

    patient: Optional[Patient] = Relationship(back_populates="symptom_records")
    prescriptions: list["Prescription"] = Relationship(back_populates="symptom_record")


class Medicine(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    disease: str = Field(index=True, max_length=120)
    name: str = Field(max_length=160)
    dosage: str = Field(max_length=240)
    precautions: str = Field(max_length=500)
    diet: str = Field(max_length=300)


class Prescription(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    symptom_record_id: int = Field(foreign_key="symptomrecord.id", index=True)
    predicted_disease: str = Field(index=True, max_length=120)
    confidence: float
    severity: str = Field(max_length=40)
    medicines_json: str = Field(sa_type=Text)
    precautions: str = Field(sa_type=Text)
    pdf_path: Optional[str] = Field(default=None, max_length=300)
    status: str = Field(default="pending_review", index=True, max_length=40)
    reviewed_by: Optional[str] = Field(default=None, max_length=120)
    reviewed_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime = Field(default_factory=utcnow)

    patient: Optional[Patient] = Relationship(back_populates="prescriptions")
    symptom_record: Optional[SymptomRecord] = Relationship(back_populates="prescriptions")


class AdminUser(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str = Field(index=True, unique=True, max_length=120)
    password_hash: str = Field(max_length=255)
    role: str = Field(default="admin", index=True, max_length=40)
    is_active: bool = Field(default=True)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class AuditEvent(SQLModel, table=True):
    """Non-PII security and clinical access audit trail."""

    id: Optional[int] = Field(default=None, primary_key=True)
    actor_username: str = Field(index=True, max_length=120)
    actor_role: str = Field(max_length=40)
    action: str = Field(index=True, max_length=80)
    resource_type: str = Field(max_length=60)
    resource_id: Optional[str] = Field(default=None, max_length=60)
    outcome: str = Field(max_length=30)
    created_at: datetime = Field(default_factory=utcnow, index=True)


class AIModelVersion(SQLModel, table=True):
    """Registry foundation for future custom-trained healthcare AI models."""

    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_name_version"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(max_length=120)
    version: str = Field(max_length=60)
    framework: str = Field(max_length=60)
    artifact_path: Optional[str] = Field(default=None, max_length=300)
    status: str = Field(default="registered", index=True, max_length=30)
    metrics_json: Optional[str] = Field(default=None, sa_type=Text)
    created_at: datetime = Field(default_factory=utcnow)


class AIInferenceRecord(SQLModel, table=True):
    """Non-PII inference metadata linked to a prescription for future model evaluation."""

    id: Optional[int] = Field(default=None, primary_key=True)
    prescription_id: int = Field(foreign_key="prescription.id", index=True)
    model_version_id: Optional[int] = Field(default=None, foreign_key="aimodelversion.id")
    model_name: str = Field(max_length=120)
    predicted_disease: str = Field(max_length=120)
    confidence: float
    severity: str = Field(max_length=40)
    latency_ms: Optional[float] = None
    created_at: datetime = Field(default_factory=utcnow, index=True)
