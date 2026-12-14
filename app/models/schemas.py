from typing import Optional

from pydantic import BaseModel, Field


class PatientCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    age: int = Field(ge=0, le=120)
    gender: str = Field(min_length=2, max_length=30)
    weight: Optional[float] = Field(default=None, ge=1, le=400)
    height: Optional[float] = Field(default=None, ge=30, le=260)
    phone: str = Field(min_length=7, max_length=30)
    existing_diseases: Optional[str] = Field(default="", max_length=500)
    blood_group: Optional[str] = Field(default="", max_length=10)


class SymptomCreate(BaseModel):
    patient_id: int
    symptoms_text: str = Field(min_length=2, max_length=2000)
    duration: Optional[str] = Field(default="", max_length=120)
    fever: bool = False
    cough: bool = False
    pain: Optional[str] = Field(default="", max_length=240)
    allergies: Optional[str] = Field(default="", max_length=240)
    previous_history: Optional[str] = Field(default="", max_length=500)


class LoginRequest(BaseModel):
    username: str
    password: str
