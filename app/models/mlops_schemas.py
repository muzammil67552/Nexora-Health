from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ExperimentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    experiment_code: str
    name: str
    task_type: str
    model_family: str
    model_architecture: str
    dataset_version_id: int
    device_target: str
    status: str
    checkpoint_dir: Optional[str] = None
    created_by: str
    created_at: datetime


class ModelVersionRegister(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    version: str = Field(min_length=1, max_length=60)
    framework: str = Field(min_length=2, max_length=60)
    model_family: str = Field(min_length=2, max_length=80)
    architecture: str = Field(min_length=2, max_length=120)
    task_type: str = Field(min_length=2, max_length=60)
    artifact_filename: str = Field(min_length=3, max_length=200)
    experiment_id: Optional[int] = Field(default=None, ge=1)
    dataset_version_id: Optional[int] = Field(default=None, ge=1)


class ModelVersionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    version: str
    framework: str
    model_family: str
    architecture: str
    task_type: str
    artifact_checksum: Optional[str] = None
    dataset_version_id: Optional[int] = None
    status: str
    approval_status: str
    is_active: bool
    approved_by: Optional[str] = None
    approved_at: Optional[datetime] = None
    created_at: datetime


class EvaluationReportRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model_version_id: int
    dataset_version_id: int
    split_partition: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    brier_score: Optional[float] = None
    red_flag_recall: Optional[float] = None
    clinician_reviewed: bool
    reviewer_id: Optional[str] = None
    review_notes: Optional[str] = None
    created_at: datetime


class EvaluationReviewRequest(BaseModel):
    clinician_reviewed: bool = True
    review_notes: Optional[str] = Field(default=None, max_length=1000)


class CloudResultImportRequest(BaseModel):
    experiment_code: str = Field(min_length=3, max_length=80)
    model_name: str = Field(min_length=2, max_length=120)
    model_version: str = Field(min_length=1, max_length=60)
    artifact_zip_filename: str = Field(min_length=5, max_length=200)
    evaluation_report_filename: str = Field(min_length=5, max_length=200)
