from datetime import datetime
from typing import Optional

from sqlmodel import Field, SQLModel


class Patient(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    age: int
    gender: str
    weight: Optional[float] = None
    height: Optional[float] = None
    phone: str = Field(index=True, unique=True)
    existing_diseases: Optional[str] = None
    blood_group: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SymptomRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    symptoms_text: str
    duration: Optional[str] = None
    fever: bool = False
    cough: bool = False
    pain: Optional[str] = None
    allergies: Optional[str] = None
    previous_history: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Medicine(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    disease: str = Field(index=True)
    name: str
    dosage: str
    precautions: str
    diet: str


class Prescription(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    symptom_record_id: int = Field(foreign_key="symptomrecord.id")
    predicted_disease: str
    confidence: float
    severity: str
    medicines_json: str
    precautions: str
    pdf_path: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class AdminUser(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str = Field(index=True, unique=True)
    password_hash: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
