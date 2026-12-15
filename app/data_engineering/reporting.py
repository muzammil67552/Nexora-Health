from sqlmodel import Session, func, select

from app.models.entities import (
    AnnotationReview,
    DatasetQuarantineRecord,
    DatasetRecord,
    DatasetSource,
    DatasetVersion,
)


def get_data_quality_summary(session: Session) -> dict:
    """Compute real database metrics for dataset ingestion, quality, and annotation readiness."""
    total_sources = session.exec(select(func.count(DatasetSource.id))).one()
    total_versions = session.exec(select(func.count(DatasetVersion.id))).one()
    total_records = session.exec(select(func.count(DatasetRecord.id))).one()
    total_quarantined = session.exec(select(func.count(DatasetQuarantineRecord.id))).one()

    approved_records = session.exec(
        select(func.count(DatasetRecord.id)).where(DatasetRecord.annotation_status == "approved")
    ).one()
    reviewed_count = session.exec(
        select(func.count(AnnotationReview.id)).where(AnnotationReview.review_decision != "pending")
    ).one()
    disputed_count = session.exec(
        select(func.count(AnnotationReview.id)).where(AnnotationReview.disagreement_status == "disputed")
    ).one()

    label_origin_rows = session.exec(
        select(DatasetRecord.label_origin, func.count(DatasetRecord.id)).group_by(DatasetRecord.label_origin)
    ).all()
    version_status_rows = session.exec(
        select(DatasetVersion.approval_status, func.count(DatasetVersion.id)).group_by(
            DatasetVersion.approval_status
        )
    ).all()

    total_imported = total_records + total_quarantined
    return {
        "total_sources": total_sources,
        "total_versions": total_versions,
        "total_imported_records": total_imported,
        "accepted_records": total_records,
        "rejected_records": total_quarantined,
        "approved_records": approved_records,
        "annotation_completion_rate": round((approved_records / total_records) * 100, 2)
        if total_records
        else 0.0,
        "reviewed_annotations": reviewed_count,
        "disputed_annotations": disputed_count,
        "label_origin_distribution": [{"label_origin": k, "count": v} for k, v in label_origin_rows],
        "version_status_distribution": [{"status": k, "count": v} for k, v in version_status_rows],
    }
