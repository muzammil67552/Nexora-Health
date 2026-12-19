from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


SourceCategory = Literal[
    "public_research",
    "open_healthcare",
    "licensed_commercial",
    "institution_approved",
    "organization_consented",
    "expert_reviewed",
]

TaskType = Literal[
    "symptom_understanding",
    "disease_knowledge",
    "clinical_qa",
    "clinical_case",
    "terminology_mapping",
]

LabelOrigin = Literal[
    "patient_reported",
    "machine_predicted",
    "clinician_reviewed",
    "confirmed_diagnosis",
    "historical_condition",
]

AnnotationStatus = Literal[
    "imported",
    "pending_validation",
    "pending_annotation",
    "under_medical_review",
    "approved",
    "rejected",
    "needs_correction",
]


class DatasetSourceCreate(BaseModel):
    dataset_code: str = Field(min_length=3, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(min_length=3, max_length=200)
    source_organization: str = Field(min_length=2, max_length=200)
    source_url: Optional[str] = Field(default=None, max_length=500)
    description: str = Field(min_length=5, max_length=2000)
    domain: str = Field(min_length=2, max_length=80)
    source_category: SourceCategory
    collection_date: Optional[str] = Field(default=None, max_length=40)
    publication_date: Optional[str] = Field(default=None, max_length=40)
    license_name: str = Field(min_length=2, max_length=120)
    usage_permissions: str = Field(min_length=3, max_length=1000)
    commercial_allowed: bool = False
    commercial_restrictions: Optional[str] = Field(default=None, max_length=1000)
    redistribution_restrictions: Optional[str] = Field(default=None, max_length=1000)
    attribution_requirements: Optional[str] = Field(default=None, max_length=1000)
    original_format: Literal["csv", "json", "jsonl"] = "csv"
    source_version: str = Field(min_length=1, max_length=60)


class DatasetSourceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_code: str
    name: str
    source_organization: str
    source_url: Optional[str] = None
    domain: str
    source_category: str
    license_name: str
    commercial_allowed: bool
    original_format: str
    source_version: str
    verification_status: str
    approval_status: str
    owner_username: str
    imported_at: datetime


class DatasetSourceApproval(BaseModel):
    verification_status: Literal["verified", "rejected"]
    approval_status: Literal["approved", "rejected"]


class DatasetIngestRequest(BaseModel):
    source_id: int = Field(ge=1)
    dataset_name: str = Field(min_length=3, max_length=120, pattern=r"^[a-zA-Z0-9_-]+$")
    version: str = Field(min_length=1, max_length=60)
    task_type: TaskType
    raw_filename: str = Field(min_length=3, max_length=200)
    default_label_origin: LabelOrigin = "patient_reported"


class DatasetVersionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source_id: int
    dataset_name: str
    version: str
    source_version: str
    task_type: str
    total_records: int
    accepted_records: int
    rejected_records: int
    missing_value_rate: float
    duplicate_rate: float
    processing_config_version: str
    cleaning_pipeline_version: str
    annotation_status: str
    review_status: str
    approval_status: str
    checksum_sha256: str
    split_methodology: Optional[str] = None
    split_seed: Optional[int] = None
    created_by: str
    created_at: datetime


class DatasetSplitRequest(BaseModel):
    train_ratio: float = Field(default=0.70, gt=0.1, lt=0.95)
    val_ratio: float = Field(default=0.15, ge=0.05, lt=0.5)
    test_ratio: float = Field(default=0.15, ge=0.05, lt=0.5)
    random_seed: int = Field(default=42, ge=0)


class AnnotationReviewCreate(BaseModel):
    label_assigned: str = Field(min_length=1, max_length=200)
    label_source: str = Field(min_length=2, max_length=80)
    evidence_reference: Optional[str] = Field(default=None, max_length=500)
    confidence_notes: Optional[str] = Field(default=None, max_length=1000)
    disagreement_status: Literal["none", "disputed", "resolved"] = "none"
    review_decision: Literal["pending", "approved", "rejected", "needs_correction"] = "pending"


class AnnotationReviewRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    record_id: int
    annotator_id: str
    reviewer_id: Optional[str] = None
    label_assigned: str
    label_source: str
    disagreement_status: str
    review_decision: str
    revision_number: int
    annotated_at: datetime
    reviewed_at: Optional[datetime] = None


class QuarantineRecordRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source_id: int
    dataset_version_id: Optional[int] = None
    raw_row_number: int
    reason_code: str
    reason_detail: str
    redacted_payload_json: str
    created_at: datetime


class BatchAnnotationReviewRequest(BaseModel):
    label_source: str = Field(min_length=2, max_length=80)
    evidence_reference: str = Field(min_length=3, max_length=500)
    review_decision: Literal["approved", "rejected", "needs_correction"] = "approved"
    confidence_notes: Optional[str] = Field(default=None, max_length=1000)
