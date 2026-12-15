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
    model_family: str = Field(default="traditional_ml", max_length=80)
    architecture: str = Field(default="tfidf_voting", max_length=120)
    task_type: str = Field(default="clinical_classification", index=True, max_length=60)
    artifact_path: Optional[str] = Field(default=None, max_length=300)
    artifact_checksum: Optional[str] = Field(default=None, max_length=64)
    experiment_id: Optional[int] = Field(default=None, foreign_key="trainingexperiment.id")
    dataset_version_id: Optional[int] = Field(default=None, foreign_key="datasetversion.id")
    evaluation_report_path: Optional[str] = Field(default=None, max_length=400)
    status: str = Field(default="draft", index=True, max_length=30)
    approval_status: str = Field(default="draft", index=True, max_length=30)
    is_active: bool = Field(default=False, index=True)
    approved_by: Optional[str] = Field(default=None, max_length=120)
    approved_at: Optional[datetime] = None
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
    is_fallback: bool = Field(default=False)
    inference_status: str = Field(default="success", max_length=30)
    created_at: datetime = Field(default_factory=utcnow, index=True)


class TrainingExperiment(SQLModel, table=True):
    """Tracked AI training experiment metadata (independent from patient OPD routes)."""

    id: Optional[int] = Field(default=None, primary_key=True)
    experiment_code: str = Field(index=True, unique=True, max_length=80)
    name: str = Field(max_length=200)
    task_type: str = Field(index=True, max_length=60)
    model_family: str = Field(max_length=80)
    model_architecture: str = Field(max_length=120)
    dataset_version_id: int = Field(foreign_key="datasetversion.id", index=True)
    config_json: str = Field(sa_type=Text)
    device_target: str = Field(default="cpu", max_length=20)
    status: str = Field(default="created", index=True, max_length=30)
    metrics_json: Optional[str] = Field(default=None, sa_type=Text)
    artifact_path: Optional[str] = Field(default=None, max_length=400)
    checkpoint_dir: Optional[str] = Field(default=None, max_length=400)
    duration_seconds: Optional[float] = None
    created_by: str = Field(max_length=120)
    created_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime = Field(default_factory=utcnow)


class EvaluationReport(SQLModel, table=True):
    """Structured clinical and ML evaluation metrics on isolated validation/test splits."""

    id: Optional[int] = Field(default=None, primary_key=True)
    model_version_id: int = Field(foreign_key="aimodelversion.id", index=True)
    experiment_id: Optional[int] = Field(default=None, foreign_key="trainingexperiment.id")
    dataset_version_id: int = Field(foreign_key="datasetversion.id", index=True)
    split_partition: str = Field(max_length=20)
    accuracy: float = Field(default=0.0)
    macro_f1: float = Field(default=0.0)
    weighted_f1: float = Field(default=0.0)
    brier_score: Optional[float] = None
    red_flag_recall: Optional[float] = None
    metrics_json: str = Field(sa_type=Text)
    clinician_reviewed: bool = Field(default=False, index=True)
    reviewer_id: Optional[str] = Field(default=None, max_length=120)
    review_notes: Optional[str] = Field(default=None, sa_type=Text)
    created_at: datetime = Field(default_factory=utcnow, index=True)


class DatasetSource(SQLModel, table=True):
    """Provenance, licensing, and governance registry for healthcare datasets."""

    id: Optional[int] = Field(default=None, primary_key=True)
    dataset_code: str = Field(index=True, unique=True, max_length=80)
    name: str = Field(max_length=200)
    source_organization: str = Field(max_length=200)
    source_url: Optional[str] = Field(default=None, max_length=500)
    description: str = Field(sa_type=Text)
    domain: str = Field(index=True, max_length=80)
    source_category: str = Field(index=True, max_length=60)
    collection_date: Optional[str] = Field(default=None, max_length=40)
    publication_date: Optional[str] = Field(default=None, max_length=40)
    license_name: str = Field(max_length=120)
    usage_permissions: str = Field(sa_type=Text)
    commercial_allowed: bool = Field(default=False)
    commercial_restrictions: Optional[str] = Field(default=None, sa_type=Text)
    redistribution_restrictions: Optional[str] = Field(default=None, sa_type=Text)
    attribution_requirements: Optional[str] = Field(default=None, sa_type=Text)
    original_format: str = Field(max_length=30)
    source_version: str = Field(max_length=60)
    verification_status: str = Field(default="pending", index=True, max_length=30)
    approval_status: str = Field(default="pending", index=True, max_length=30)
    owner_username: str = Field(max_length=120)
    imported_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime = Field(default_factory=utcnow)


class DatasetVersion(SQLModel, table=True):
    """Immutable versioned dataset release metadata for reproducible ML training."""

    __table_args__ = (UniqueConstraint("dataset_name", "version", name="uq_dataset_name_version"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    source_id: int = Field(foreign_key="datasetsource.id", index=True)
    dataset_name: str = Field(index=True, max_length=120)
    version: str = Field(max_length=60)
    source_version: str = Field(max_length=60)
    task_type: str = Field(index=True, max_length=60)
    total_records: int = Field(default=0)
    accepted_records: int = Field(default=0)
    rejected_records: int = Field(default=0)
    missing_value_rate: float = Field(default=0.0)
    duplicate_rate: float = Field(default=0.0)
    processing_config_version: str = Field(max_length=40)
    cleaning_pipeline_version: str = Field(max_length=40)
    annotation_status: str = Field(default="pending_annotation", index=True, max_length=40)
    review_status: str = Field(default="pending_review", index=True, max_length=40)
    approval_status: str = Field(default="draft", index=True, max_length=30)
    checksum_sha256: str = Field(max_length=64)
    artifact_path: Optional[str] = Field(default=None, max_length=400)
    report_path: Optional[str] = Field(default=None, max_length=400)
    split_methodology: Optional[str] = Field(default=None, max_length=80)
    split_seed: Optional[int] = None
    created_by: str = Field(max_length=120)
    created_at: datetime = Field(default_factory=utcnow, index=True)


class DatasetRecord(SQLModel, table=True):
    """Normalized clinical dataset record with strict label-origin and terminology tracking."""

    id: Optional[int] = Field(default=None, primary_key=True)
    source_id: int = Field(foreign_key="datasetsource.id", index=True)
    dataset_version_id: Optional[int] = Field(default=None, foreign_key="datasetversion.id", index=True)
    external_record_ref: str = Field(max_length=120)
    subject_group_key: str = Field(index=True, max_length=120)
    task_type: str = Field(index=True, max_length=60)
    label_origin: str = Field(index=True, max_length=50)
    title_or_concept: str = Field(index=True, max_length=200)
    normalized_concept: str = Field(index=True, max_length=200)
    symptoms_text: Optional[str] = Field(default=None, sa_type=Text)
    description: Optional[str] = Field(default=None, sa_type=Text)
    question_text: Optional[str] = Field(default=None, sa_type=Text)
    answer_text: Optional[str] = Field(default=None, sa_type=Text)
    duration: Optional[str] = Field(default=None, max_length=120)
    severity: Optional[str] = Field(default=None, max_length=40)
    onset: Optional[str] = Field(default=None, max_length=80)
    associated_symptoms: Optional[str] = Field(default=None, sa_type=Text)
    risk_factors: Optional[str] = Field(default=None, sa_type=Text)
    red_flags: Optional[str] = Field(default=None, sa_type=Text)
    clinical_context: Optional[str] = Field(default=None, sa_type=Text)
    terminology_system: Optional[str] = Field(default=None, max_length=40)
    terminology_code: Optional[str] = Field(default=None, max_length=60)
    terminology_version: Optional[str] = Field(default=None, max_length=40)
    terminology_source: Optional[str] = Field(default=None, max_length=120)
    split_partition: str = Field(default="unassigned", index=True, max_length=20)
    content_hash: str = Field(index=True, max_length=64)
    annotation_status: str = Field(default="imported", index=True, max_length=40)
    is_synthetic: bool = Field(default=False)
    created_at: datetime = Field(default_factory=utcnow, index=True)
    updated_at: datetime = Field(default_factory=utcnow)


class DatasetQuarantineRecord(SQLModel, table=True):
    """Traceable non-PII quarantine record for rejected, duplicate, or invalid dataset rows."""

    id: Optional[int] = Field(default=None, primary_key=True)
    source_id: int = Field(foreign_key="datasetsource.id", index=True)
    dataset_version_id: Optional[int] = Field(default=None, foreign_key="datasetversion.id", index=True)
    raw_row_number: int
    reason_code: str = Field(index=True, max_length=60)
    reason_detail: str = Field(max_length=500)
    redacted_payload_json: str = Field(sa_type=Text)
    content_hash: Optional[str] = Field(default=None, max_length=64)
    created_at: datetime = Field(default_factory=utcnow, index=True)


class AnnotationReview(SQLModel, table=True):
    """Clinician annotation, evidence reference, and disagreement tracking for dataset records."""

    id: Optional[int] = Field(default=None, primary_key=True)
    record_id: int = Field(foreign_key="datasetrecord.id", index=True)
    annotator_id: str = Field(max_length=120)
    reviewer_id: Optional[str] = Field(default=None, max_length=120)
    label_assigned: str = Field(max_length=200)
    label_source: str = Field(max_length=80)
    evidence_reference: Optional[str] = Field(default=None, max_length=500)
    confidence_notes: Optional[str] = Field(default=None, sa_type=Text)
    disagreement_status: str = Field(default="none", index=True, max_length=30)
    review_decision: str = Field(default="pending", index=True, max_length=30)
    revision_number: int = Field(default=1)
    annotated_at: datetime = Field(default_factory=utcnow)
    reviewed_at: Optional[datetime] = None
