import hashlib
from datetime import datetime, timezone
from pathlib import Path

from sqlmodel import Session, select

from app.config import get_settings
from app.models.entities import AIModelVersion, EvaluationReport


VALID_LIFECYCLE_STATUSES = {
    "draft",
    "training",
    "evaluation",
    "candidate",
    "approved",
    "deprecated",
    "archived",
}


def compute_artifact_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_safe_model_artifact_path(relative_or_name: str) -> Path:
    """Resolve a model artifact safely inside storage/ai/artifacts/ or app/ai_models/."""
    settings = get_settings()
    artifacts_dir = (settings.ai_storage_dir / "artifacts").resolve()
    safe_name = Path(relative_or_name).name
    if not safe_name or safe_name != relative_or_name:
        raise ValueError("Model artifact path must be a safe filename without directory traversal.")
    candidate = (artifacts_dir / safe_name).resolve()
    if candidate.parent != artifacts_dir:
        raise ValueError("Artifact path traversal detected.")
    return candidate


def verify_artifact_integrity(artifact_path: Path, expected_checksum: str | None) -> bool:
    """Verify artifact existence and SHA-256 checksum before loading serialized weights."""
    if not artifact_path.exists():
        return False
    if not expected_checksum:
        return False
    return compute_artifact_sha256(artifact_path) == expected_checksum


def approve_model_version(
    session: Session,
    *,
    model: AIModelVersion,
    approver_username: str,
) -> AIModelVersion:
    """Approve a candidate model version only if it has a clinician-reviewed EvaluationReport."""
    reviewed_eval = session.exec(
        select(EvaluationReport).where(
            EvaluationReport.model_version_id == model.id,
            EvaluationReport.clinician_reviewed == True,  # noqa: E712
        )
    ).first()
    if not reviewed_eval:
        raise ValueError(
            "ModelVersion cannot be approved without at least one clinician-reviewed EvaluationReport."
        )

    model.status = "approved"
    model.approval_status = "approved"
    model.approved_by = approver_username
    model.approved_at = datetime.now(timezone.utc)
    session.add(model)
    session.commit()
    session.refresh(model)
    return model


def activate_model_version(session: Session, *, model: AIModelVersion) -> AIModelVersion:
    """Activate an approved model version for inference while preserving prior versions for rollback."""
    if model.approval_status != "approved" or model.status != "approved":
        raise ValueError("Only an approved AIModelVersion can be activated.")

    currently_active = session.exec(
        select(AIModelVersion).where(
            AIModelVersion.task_type == model.task_type,
            AIModelVersion.is_active == True,  # noqa: E712
        )
    ).all()
    for active in currently_active:
        active.is_active = False
        session.add(active)

    model.is_active = True
    session.add(model)
    session.commit()
    session.refresh(model)
    return model


def rollback_to_previous_approved(session: Session, *, task_type: str, current_model_id: int) -> AIModelVersion:
    """Roll back active inference to the most recently approved prior model version."""
    previous = session.exec(
        select(AIModelVersion)
        .where(
            AIModelVersion.task_type == task_type,
            AIModelVersion.approval_status == "approved",
            AIModelVersion.id != current_model_id,
        )
        .order_by(AIModelVersion.approved_at.desc())
    ).first()
    if not previous:
        raise ValueError("No previous approved AIModelVersion available for rollback.")
    return activate_model_version(session, model=previous)
