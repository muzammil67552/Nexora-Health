import hashlib
from pathlib import Path

from sqlmodel import Session, select

from app.models.entities import (
    AnnotationReview,
    DatasetRecord,
    DatasetSource,
    DatasetVersion,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_approved_dataset_partitions(
    session: Session,
    *,
    dataset_version_id: int,
    allowed_label_origins: list[str],
    include_synthetic: bool = False,
    verify_checksum: bool = True,
) -> dict[str, list[DatasetRecord]]:
    """Load approved, non-disputed DatasetRecords partitioned by train/validation/test without leakage."""
    version = session.get(DatasetVersion, dataset_version_id)
    if not version:
        raise ValueError(f"DatasetVersion {dataset_version_id} not found.")
    if version.approval_status != "approved":
        raise ValueError("DatasetVersion must have approval_status='approved' before training.")

    source = session.get(DatasetSource, version.source_id)
    if not source or source.approval_status != "approved":
        raise ValueError("DatasetSource must be approved before training.")

    if verify_checksum and version.artifact_path:
        artifact = Path(version.artifact_path)
        if not artifact.exists():
            raise FileNotFoundError("DatasetVersion validated artifact file is missing.")
        if not version.checksum_sha256:
            raise ValueError("DatasetVersion checksum_sha256 is missing.")

    disputed_record_ids = set(
        session.exec(
            select(AnnotationReview.record_id).where(AnnotationReview.disagreement_status == "disputed")
        ).all()
    )

    records = session.exec(
        select(DatasetRecord).where(
            DatasetRecord.dataset_version_id == dataset_version_id,
            DatasetRecord.annotation_status == "approved",
            DatasetRecord.label_origin.in_(allowed_label_origins),
        )
    ).all()

    partitions: dict[str, list[DatasetRecord]] = {"train": [], "validation": [], "test": []}
    seen_groups: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}

    for rec in records:
        if rec.id in disputed_record_ids:
            continue
        if not include_synthetic and rec.is_synthetic:
            continue
        if rec.split_partition not in partitions:
            continue
        partitions[rec.split_partition].append(rec)
        seen_groups[rec.split_partition].add(rec.subject_group_key)

    overlap = (
        (seen_groups["train"] & seen_groups["test"])
        | (seen_groups["train"] & seen_groups["validation"])
        | (seen_groups["validation"] & seen_groups["test"])
    )
    if overlap:
        raise ValueError("Patient/group leakage detected across dataset partitions.")

    return partitions
