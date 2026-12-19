from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PatientCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    age: int = Field(ge=0, le=120)
    gender: str = Field(min_length=2, max_length=30)
    weight: Optional[float] = Field(default=None, ge=1, le=400)
    height: Optional[float] = Field(default=None, ge=30, le=260)
    phone: str = Field(min_length=7, max_length=30)
    existing_diseases: Optional[str] = Field(default="", max_length=500)
    blood_group: Optional[str] = Field(default="", max_length=10)


class PatientUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    age: Optional[int] = Field(default=None, ge=0, le=120)
    gender: Optional[str] = Field(default=None, min_length=2, max_length=30)
    weight: Optional[float] = Field(default=None, ge=1, le=400)
    height: Optional[float] = Field(default=None, ge=30, le=260)
    existing_diseases: Optional[str] = Field(default=None, max_length=500)
    blood_group: Optional[str] = Field(default=None, max_length=10)
    status: Optional[str] = Field(default=None, max_length=30)


class PatientRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    age: int
    gender: str
    weight: Optional[float] = None
    height: Optional[float] = None
    phone: str
    existing_diseases: Optional[str] = None
    blood_group: Optional[str] = None
    status: str = "active"
    created_at: datetime


class PatientRegistrationResponse(BaseModel):
    patient: PatientRead
    duplicate: bool
    diagnosed: bool


class PaginatedPatientsResponse(BaseModel):
    items: list[PatientRead]
    total: int
    limit: int
    offset: int


class SymptomCreate(BaseModel):
    patient_id: int = Field(ge=1)
    symptoms_text: str = Field(min_length=2, max_length=2000)
    duration: Optional[str] = Field(default="", max_length=120)
    fever: bool = False
    cough: bool = False
    pain: Optional[str] = Field(default="", max_length=240)
    allergies: Optional[str] = Field(default="", max_length=240)
    previous_history: Optional[str] = Field(default="", max_length=500)


class SymptomRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    symptoms_text: str
    duration: Optional[str] = None
    fever: bool
    cough: bool
    pain: Optional[str] = None
    allergies: Optional[str] = None
    previous_history: Optional[str] = None
    created_at: datetime


class MedicineItem(BaseModel):
    name: str
    dosage: str
    precautions: str
    diet: str


class PrescriptionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    symptom_record_id: int
    predicted_disease: str
    confidence: float
    severity: str
    precautions: str
    pdf_path: Optional[str] = None
    status: str = "pending_review"
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    created_at: datetime


class PrescriptionDetailResponse(BaseModel):
    patient: PatientRead
    symptom: SymptomRead
    prescription: PrescriptionRead
    medicines: list[MedicineItem]


class PatientHistoryResponse(BaseModel):
    patient: PatientRead
    prescriptions: list[PrescriptionRead]
    total: int
    limit: int
    offset: int


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=200)


class LoginResponse(BaseModel):
    ok: bool
    username: str
    role: str


class PrescriptionReviewRequest(BaseModel):
    status: Literal["reviewed", "needs_correction", "rejected"] = "reviewed"


class StaffUserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=120, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=10, max_length=200)
    role: Literal["admin", "clinician"] = "clinician"


class StaffUserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    role: str
    is_active: bool
    created_at: datetime
