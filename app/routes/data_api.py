import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlmodel import Session, func, select

from app.data_engineering.compatibility import audit_legacy_datasets
from app.data_engineering.ingestion import ingest_dataset_file
from app.data_engineering.reporting import get_data_quality_summary
from app.data_engineering.splitting import assign_leakage_free_splits
from app.database.connection import get_session
from app.models.data_schemas import (
    AnnotationReviewCreate,
    AnnotationReviewRead,
    BatchAnnotationReviewRequest,
    DatasetIngestRequest,
    DatasetSourceApproval,
    DatasetSourceCreate,
    DatasetSourceRead,
    DatasetSplitRequest,
    DatasetVersionRead,
    QuarantineRecordRead,
)
from app.models.entities import (
    AnnotationReview,
    DatasetQuarantineRecord,
    DatasetRecord,
    DatasetSource,
    DatasetVersion,
)
from app.repositories.audit_repository import record_audit_event
from app.utils.security import require_admin_api, require_clinical_staff_api


router = APIRouter(prefix="/api/data", tags=["data-engineering"])
logger = logging.getLogger(__name__)


@router.post("/sources", response_model=DatasetSourceRead, status_code=status.HTTP_201_CREATED)
def register_dataset_source(
    payload: DatasetSourceCreate,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    existing = session.exec(
        select(DatasetSource).where(DatasetSource.dataset_code == payload.dataset_code)
    ).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Dataset source code already exists.",
        )

    source = DatasetSource(**payload.model_dump(), owner_username=actor)
    session.add(source)
    session.commit()
    session.refresh(source)
    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="data.source.create",
        resource_type="dataset_source",
        resource_id=source.id,
    )
    return DatasetSourceRead.model_validate(source)


@router.get("/sources")
def list_dataset_sources(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    total = session.exec(select(func.count(DatasetSource.id))).one()
    items = session.exec(
        select(DatasetSource).order_by(DatasetSource.imported_at.desc()).offset(offset).limit(limit)
    ).all()
    return {
        "items": [DatasetSourceRead.model_validate(item) for item in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.post("/sources/{source_id}/approve", response_model=DatasetSourceRead)
def approve_dataset_source(
    source_id: int,
    payload: DatasetSourceApproval,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    source = session.get(DatasetSource, source_id)
    if not source:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset source not found")

    source.verification_status = payload.verification_status
    source.approval_status = payload.approval_status
    source.updated_at = datetime.now(timezone.utc)
    session.add(source)
    session.commit()
    session.refresh(source)
    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="data.source.approve",
        resource_type="dataset_source",
        resource_id=source.id,
    )
    return DatasetSourceRead.model_validate(source)


@router.post("/ingest", response_model=DatasetVersionRead, status_code=status.HTTP_201_CREATED)
def ingest_dataset(
    payload: DatasetIngestRequest,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    source = session.get(DatasetSource, payload.source_id)
    if not source:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset source not found")

    existing_version = session.exec(
        select(DatasetVersion).where(
            DatasetVersion.dataset_name == payload.dataset_name,
            DatasetVersion.version == payload.version,
        )
    ).first()
    if existing_version:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Dataset version already exists. Immutable versions cannot be overwritten.",
        )

    try:
        version_obj = ingest_dataset_file(
            session,
            source=source,
            dataset_name=payload.dataset_name,
            version=payload.version,
            task_type=payload.task_type,
            raw_filename=payload.raw_filename,
            default_label_origin=payload.default_label_origin,
            actor_username=actor,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception:
        logger.exception("Dataset ingestion failed for source_id=%s", payload.source_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Dataset ingestion failed.",
        )

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="data.version.ingest",
        resource_type="dataset_version",
        resource_id=version_obj.id,
    )
    return DatasetVersionRead.model_validate(version_obj)


@router.get("/versions")
def list_dataset_versions(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    total = session.exec(select(func.count(DatasetVersion.id))).one()
    items = session.exec(
        select(DatasetVersion).order_by(DatasetVersion.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return {
        "items": [DatasetVersionRead.model_validate(item) for item in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/versions/{version_id}", response_model=DatasetVersionRead)
def get_dataset_version(
    version_id: int,
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    version_obj = session.get(DatasetVersion, version_id)
    if not version_obj:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset version not found")
    return DatasetVersionRead.model_validate(version_obj)


@router.post("/versions/{version_id}/split")
def split_dataset_version(
    version_id: int,
    payload: DatasetSplitRequest,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    version_obj = session.get(DatasetVersion, version_id)
    if not version_obj:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset version not found")
    try:
        counts = assign_leakage_free_splits(
            session,
            dataset_version=version_obj,
            train_ratio=payload.train_ratio,
            val_ratio=payload.val_ratio,
            test_ratio=payload.test_ratio,
            random_seed=payload.random_seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="data.version.split",
        resource_type="dataset_version",
        resource_id=version_obj.id,
    )
    return {"version_id": version_obj.id, "split_methodology": version_obj.split_methodology, "counts": counts}


@router.post("/versions/{version_id}/approve", response_model=DatasetVersionRead)
def approve_dataset_version(
    version_id: int,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    version_obj = session.get(DatasetVersion, version_id)
    if not version_obj:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset version not found")

    disputed = session.exec(
        select(func.count(AnnotationReview.id))
        .join(DatasetRecord, AnnotationReview.record_id == DatasetRecord.id)
        .where(
            DatasetRecord.dataset_version_id == version_id,
            AnnotationReview.disagreement_status == "disputed",
        )
    ).one()
    if disputed > 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot approve dataset version while disputed annotations remain unresolved.",
        )

    version_obj.review_status = "approved"
    version_obj.approval_status = "approved"
    session.add(version_obj)
    session.commit()
    session.refresh(version_obj)
    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="data.version.approve",
        resource_type="dataset_version",
        resource_id=version_obj.id,
    )
    return DatasetVersionRead.model_validate(version_obj)


@router.post("/versions/{version_id}/review-batch")
def batch_review_version_records(
    version_id: int,
    payload: BatchAnnotationReviewRequest,
    session: Session = Depends(get_session),
    staff: dict[str, str] = Depends(require_clinical_staff_api),
):
    version_obj = session.get(DatasetVersion, version_id)
    if not version_obj:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset version not found")

    disputed_ids = set(
        session.exec(
            select(AnnotationReview.record_id).where(AnnotationReview.disagreement_status == "disputed")
        ).all()
    )
    records = session.exec(
        select(DatasetRecord).where(
            DatasetRecord.dataset_version_id == version_id,
            DatasetRecord.annotation_status.in_(["imported", "pending_validation", "pending_annotation"]),
        )
    ).all()

    now = datetime.now(timezone.utc)
    updated_count = 0
    for rec in records:
        if rec.id in disputed_ids:
            continue
        review = AnnotationReview(
            record_id=rec.id,
            annotator_id=staff["username"],
            reviewer_id=staff["username"],
            label_assigned=rec.normalized_concept,
            label_source=payload.label_source,
            evidence_reference=payload.evidence_reference,
            confidence_notes=payload.confidence_notes,
            disagreement_status="none",
            review_decision=payload.review_decision,
            revision_number=1,
            annotated_at=now,
            reviewed_at=now,
        )
        rec.annotation_status = payload.review_decision
        rec.updated_at = now
        session.add(review)
        session.add(rec)
        updated_count += 1

    if payload.review_decision == "approved" and updated_count > 0:
        version_obj.annotation_status = "approved"
        session.add(version_obj)

    session.commit()
    record_audit_event(
        session,
        actor_username=staff["username"],
        actor_role=staff["role"],
        action="data.version.review_batch",
        resource_type="dataset_version",
        resource_id=version_id,
    )
    return {
        "version_id": version_id,
        "reviewed_records": updated_count,
        "decision": payload.review_decision,
    }


@router.post("/records/{record_id}/annotations", response_model=AnnotationReviewRead)
def submit_annotation_review(
    record_id: int,
    payload: AnnotationReviewCreate,
    session: Session = Depends(get_session),
    actor: str = Depends(require_admin_api),
):
    record = session.get(DatasetRecord, record_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset record not found")

    latest_rev = session.exec(
        select(func.max(AnnotationReview.revision_number)).where(AnnotationReview.record_id == record_id)
    ).one()
    next_rev = (latest_rev or 0) + 1

    now = datetime.now(timezone.utc)
    review = AnnotationReview(
        record_id=record_id,
        annotator_id=actor,
        reviewer_id=actor if payload.review_decision != "pending" else None,
        label_assigned=payload.label_assigned,
        label_source=payload.label_source,
        evidence_reference=payload.evidence_reference,
        confidence_notes=payload.confidence_notes,
        disagreement_status=payload.disagreement_status,
        review_decision=payload.review_decision,
        revision_number=next_rev,
        annotated_at=now,
        reviewed_at=now if payload.review_decision != "pending" else None,
    )

    if payload.disagreement_status == "disputed":
        record.annotation_status = "under_medical_review"
    elif payload.review_decision in {"approved", "rejected", "needs_correction"}:
        record.annotation_status = payload.review_decision
    else:
        record.annotation_status = "under_medical_review"
    record.updated_at = now

    session.add(review)
    session.add(record)
    session.commit()
    session.refresh(review)
    record_audit_event(
        session,
        actor_username=actor,
        actor_role="admin",
        action="data.record.annotate",
        resource_type="dataset_record",
        resource_id=record_id,
    )
    return AnnotationReviewRead.model_validate(review)


@router.get("/quarantine")
def list_quarantine_records(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    total = session.exec(select(func.count(DatasetQuarantineRecord.id))).one()
    items = session.exec(
        select(DatasetQuarantineRecord)
        .order_by(DatasetQuarantineRecord.created_at.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return {
        "items": [QuarantineRecordRead.model_validate(item) for item in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/quality/summary")
def data_quality_summary(
    session: Session = Depends(get_session),
    _: str = Depends(require_admin_api),
):
    return get_data_quality_summary(session)


@router.get("/compatibility/legacy-audit")
def legacy_dataset_audit(_: str = Depends(require_admin_api)):
    return audit_legacy_datasets()
