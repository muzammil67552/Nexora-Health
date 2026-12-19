import hashlib
import json
from pathlib import Path
from typing import Any

from sqlmodel import Session, select

from app.ai_platform.registry import resolve_safe_model_artifact_path
from app.models.entities import AIModelVersion, EvaluationReport, TrainingExperiment


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_cloud_training_result(
    session: Session,
    *,
    experiment_code: str,
    model_name: str,
    model_version: str,
    artifact_zip_filename: str,
    evaluation_report_filename: str,
) -> dict[str, Any]:
    """Verify checksummed cloud GPU output and register candidate AIModelVersion + EvaluationReport."""
    experiment = session.exec(
        select(TrainingExperiment).where(TrainingExperiment.experiment_code == experiment_code)
    ).first()
    if not experiment:
        raise ValueError(f"TrainingExperiment '{experiment_code}' not found.")

    existing = session.exec(
        select(AIModelVersion).where(
            AIModelVersion.name == model_name,
            AIModelVersion.version == model_version,
        )
    ).first()
    if existing:
        raise ValueError(f"Model '{model_name}' version '{model_version}' already exists.")

    artifact_path = resolve_safe_model_artifact_path(artifact_zip_filename)
    if not artifact_path.exists() or artifact_path.suffix.lower() != ".zip":
        raise FileNotFoundError(f"Cloud model archive '{artifact_zip_filename}' not found in artifacts.")

    report_path = resolve_safe_model_artifact_path(evaluation_report_filename)
    if not report_path.exists() or report_path.suffix.lower() != ".json":
        raise FileNotFoundError(f"Evaluation report '{evaluation_report_filename}' not found in artifacts.")

    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    expected_checksum = report_data.get("artifact_checksum_sha256")
    actual_checksum = _sha256_file(artifact_path)
    if not expected_checksum or actual_checksum != expected_checksum:
        raise ValueError("SHA-256 checksum mismatch between cloud archive and evaluation report.")

    eval_metrics = report_data.get("evaluation") or {}
    split_partition = eval_metrics.get("split_partition", "validation")
    if split_partition not in {"validation", "test"}:
        raise ValueError("Evaluation report must be from 'validation' or 'test' split.")

    mv = AIModelVersion(
        name=model_name,
        version=model_version,
        framework="transformers",
        model_family=experiment.model_family,
        architecture=experiment.model_architecture,
        task_type=experiment.task_type,
        artifact_path=str(artifact_path),
        artifact_checksum=actual_checksum,
        experiment_id=experiment.id,
        dataset_version_id=experiment.dataset_version_id,
        evaluation_report_path=str(report_path),
        status="candidate",
        approval_status="pending_review",
        is_active=False,
        metrics_json=json.dumps(eval_metrics, ensure_ascii=True),
    )
    session.add(mv)
    session.flush()

    ev = EvaluationReport(
        model_version_id=mv.id,
        experiment_id=experiment.id,
        dataset_version_id=experiment.dataset_version_id,
        split_partition=split_partition,
        accuracy=float(eval_metrics.get("accuracy", 0.0)),
        macro_f1=float(eval_metrics.get("macro_f1", 0.0)),
        weighted_f1=float(eval_metrics.get("weighted_f1", 0.0)),
        brier_score=eval_metrics.get("brier_score"),
        red_flag_recall=eval_metrics.get("red_flag_recall"),
        metrics_json=json.dumps(eval_metrics, ensure_ascii=True),
        clinician_reviewed=False,
    )
    session.add(ev)
    experiment.status = "completed"
    experiment.artifact_path = str(artifact_path)
    session.add(experiment)
    session.commit()
    session.refresh(mv)
    session.refresh(ev)

    return {
        "model_version_id": mv.id,
        "evaluation_report_id": ev.id,
        "artifact_checksum": actual_checksum,
        "accuracy": ev.accuracy,
        "macro_f1": ev.macro_f1,
        "status": "candidate_pending_review",
    }
