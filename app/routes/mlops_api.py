import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlmodel import Session, func, select

from app.ai_platform.architecture_catalog import get_architecture_catalog
from app.ai_platform.baseline_trainer import run_stage1_baseline_experiment
from app.ai_platform.cloud_export import export_cloud_training_bundle
from app.ai_platform.cloud_import import import_cloud_training_result
from app.ai_platform.config_schema import TrainingConfig
from app.ai_platform.dataset_loader import load_approved_dataset_partitions
from app.ai_platform.registry import (
    activate_model_version,
    approve_model_version,
    compute_artifact_sha256,
    resolve_safe_model_artifact_path,
    rollback_to_previous_approved,
)
from app.ai_platform.training_engine import (
    DataPreparationPipeline,
    ExperimentTracker,
    resolve_compute_device,
)
from app.database.connection import get_session
from app.models.entities import AIModelVersion, EvaluationReport, TrainingExperiment
from app.models.mlops_schemas import (
    CloudResultImportRequest,
    EvaluationReportRead,
    EvaluationReviewRequest,
    ExperimentRead,
    ModelVersionRead,
    ModelVersionRegister,
)
from app.repositories.audit_repository import record_audit_event
from app.services.ai_service import predictor
from app.utils.security import require_admin_api, require_clinical_staff_api


router = APIRouter(prefix="/api/mlops", tags=["mlops"])
logger = logging.getLogger(__name__)


@router.get("/architectures")
def list_candidate_architectures(_: str = Depends(require_admin_api)):
    return {"architectures": get_architecture_catalog()}


@router.post("/experiments", response_model=ExperimentRead, status_code=status.HTTP_201_CREATED)
def create_training_experiment(
    config: TrainingConfig,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    existing = session.exec(
        select(TrainingExperiment).where(TrainingExperiment.experiment_code == config.experiment_code)
    ).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Experiment code already exists.",
        )

    try:
        resolved_device = resolve_compute_device(config.device)
        partitions = load_approved_dataset_partitions(
            session,
            dataset_version_id=config.dataset_version_id,
            allowed_label_origins=config.allowed_label_origins,
            include_synthetic=config.include_synthetic,
        )
        prepared = DataPreparationPipeline().prepare(partitions, config)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    tracker = ExperimentTracker()
    experiment = tracker.create_experiment(session, config=config, actor_username=actor)
    tracker.mark_status(
        session,
        experiment,
        "prepared",
        metrics={
            "resolved_device": resolved_device,
            "train_count": len(prepared["splits"]["train"]),
            "validation_count": len(prepared["splits"]["validation"]),
            "test_count": len(prepared["splits"]["test"]),
            "num_labels": len(prepared["label_to_id"]),
        },
    )
    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.experiment.create",
        resource_type="training_experiment",
        resource_id=experiment.id,
    )
    return ExperimentRead.model_validate(experiment)


@router.get("/experiments")
def list_experiments(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    total = session.exec(select(func.count(TrainingExperiment.id))).one()
    items = session.exec(
        select(TrainingExperiment).order_by(TrainingExperiment.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return {
        "items": [ExperimentRead.model_validate(item) for item in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.post("/experiments/{experiment_id}/run-baseline")
def run_baseline_experiment(
    experiment_id: int,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    experiment = session.get(TrainingExperiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training experiment not found.")
    try:
        result = run_stage1_baseline_experiment(
            session,
            experiment=experiment,
            actor_username=actor,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception:
        logger.exception("Baseline training failed for experiment_id=%s", experiment_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Baseline experiment execution failed.",
        )

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.experiment.run_baseline",
        resource_type="training_experiment",
        resource_id=experiment_id,
    )
    return result


@router.post("/experiments/{experiment_id}/export-bundle")
def export_experiment_bundle(
    experiment_id: int,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    experiment = session.get(TrainingExperiment, experiment_id)
    if not experiment:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training experiment not found.")
    try:
        result = export_cloud_training_bundle(session, experiment=experiment)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.experiment.export_bundle",
        resource_type="training_experiment",
        resource_id=experiment_id,
    )
    return result


@router.post("/models", response_model=ModelVersionRead, status_code=status.HTTP_201_CREATED)
def register_model_version(
    payload: ModelVersionRegister,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    existing = session.exec(
        select(AIModelVersion).where(
            AIModelVersion.name == payload.name,
            AIModelVersion.version == payload.version,
        )
    ).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Model name and version already exist.",
        )

    try:
        artifact_path = resolve_safe_model_artifact_path(payload.artifact_filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not artifact_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model artifact file not found.")

    checksum = compute_artifact_sha256(artifact_path)
    model = AIModelVersion(
        name=payload.name,
        version=payload.version,
        framework=payload.framework,
        model_family=payload.model_family,
        architecture=payload.architecture,
        task_type=payload.task_type,
        artifact_path=str(artifact_path),
        artifact_checksum=checksum,
        experiment_id=payload.experiment_id,
        dataset_version_id=payload.dataset_version_id,
        status="candidate",
        approval_status="pending_review",
        is_active=False,
    )
    session.add(model)
    session.commit()
    session.refresh(model)
    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.model.register",
        resource_type="ai_model_version",
        resource_id=model.id,
    )
    return ModelVersionRead.model_validate(model)


@router.post("/models/import-cloud-result", status_code=status.HTTP_201_CREATED)
def import_cloud_result(
    payload: CloudResultImportRequest,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    try:
        result = import_cloud_training_result(
            session,
            experiment_code=payload.experiment_code,
            model_name=payload.model_name,
            model_version=payload.model_version,
            artifact_zip_filename=payload.artifact_zip_filename,
            evaluation_report_filename=payload.evaluation_report_filename,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.model.import_cloud_result",
        resource_type="ai_model_version",
        resource_id=result["model_version_id"],
    )
    return result


@router.get("/models")
def list_model_versions(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    total = session.exec(select(func.count(AIModelVersion.id))).one()
    items = session.exec(
        select(AIModelVersion).order_by(AIModelVersion.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return {
        "items": [ModelVersionRead.model_validate(item) for item in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.post("/models/{model_id}/approve", response_model=ModelVersionRead)
def approve_model(
    model_id: int,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    model = session.get(AIModelVersion, model_id)
    if not model:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model version not found.")
    try:
        updated = approve_model_version(session, model=model, approver_username=actor)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.model.approve",
        resource_type="ai_model_version",
        resource_id=updated.id,
    )
    return ModelVersionRead.model_validate(updated)


@router.post("/models/{model_id}/activate", response_model=ModelVersionRead)
def activate_model(
    model_id: int,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    model = session.get(AIModelVersion, model_id)
    if not model:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model version not found.")
    try:
        updated = activate_model_version(session, model=model)
        predictor.reload_from_registry(session)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.model.activate",
        resource_type="ai_model_version",
        resource_id=updated.id,
    )
    return ModelVersionRead.model_validate(updated)


@router.post("/models/{model_id}/rollback", response_model=ModelVersionRead)
def rollback_model(
    model_id: int,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    model = session.get(AIModelVersion, model_id)
    if not model:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model version not found.")
    try:
        rolled_back = rollback_to_previous_approved(
            session, task_type=model.task_type, current_model_id=model.id
        )
        predictor.reload_from_registry(session)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="mlops.model.rollback",
        resource_type="ai_model_version",
        resource_id=rolled_back.id,
    )
    return ModelVersionRead.model_validate(rolled_back)


@router.post("/evaluations/{report_id}/review", response_model=EvaluationReportRead)
def review_evaluation_report(
    report_id: int,
    payload: EvaluationReviewRequest,
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    report = session.get(EvaluationReport, report_id)
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation report not found.")
    report.clinician_reviewed = payload.clinician_reviewed
    report.reviewer_id = staff["username"]
    report.review_notes = payload.review_notes
    session.add(report)
    session.commit()
    session.refresh(report)
    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="mlops.evaluation.review",
        resource_type="evaluation_report",
        resource_id=report.id,
    )
    return EvaluationReportRead.model_validate(report)


@router.get("/models/{model_id}/evaluations")
def list_model_evaluations(
    model_id: int,
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    items = session.exec(
        select(EvaluationReport)
        .where(EvaluationReport.model_version_id == model_id)
        .order_by(EvaluationReport.created_at.desc())
    ).all()
    return {"items": [EvaluationReportRead.model_validate(item) for item in items]}
