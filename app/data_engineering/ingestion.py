import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from sqlmodel import Session

from app.config import get_settings
from app.data_engineering.cleaning import (
    compute_content_hash,
    normalize_medical_concept,
    normalize_text,
)
from app.data_engineering.privacy import detect_pii_indicators, redact_record_for_quarantine
from app.data_engineering.validation import inspect_schema, validate_row
from app.models.entities import (
    DatasetQuarantineRecord,
    DatasetRecord,
    DatasetSource,
    DatasetVersion,
)


def resolve_safe_raw_dataset_path(filename: str) -> Path:
    """Resolve a raw dataset filename safely inside storage/datasets/raw/."""
    settings = get_settings()
    raw_dir = (settings.datasets_storage_dir / "raw").resolve()
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename:
        raise ValueError("Invalid raw dataset filename.")
    if Path(safe_name).suffix.lower() not in {".csv", ".json", ".jsonl"}:
        raise ValueError("Unsupported dataset format. Allowed: .csv, .json, .jsonl")
    candidate = (raw_dir / safe_name).resolve()
    if candidate.parent != raw_dir:
        raise ValueError("Path traversal detected.")
    return candidate


def _load_rows(file_path: Path) -> list[dict[str, Any]]:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of objects.")
        return [dict(item) for item in data]
    raise ValueError(f"Unsupported format: {suffix}")


def _sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_dataset_file(
    session: Session,
    *,
    source: DatasetSource,
    dataset_name: str,
    version: str,
    task_type: str,
    raw_filename: str,
    default_label_origin: str,
    actor_username: str,
) -> DatasetVersion:
    """Validate, clean, normalize, de-identify-check, and version an approved dataset file."""
    if source.approval_status != "approved":
        raise ValueError("DatasetSource must be approved before ingestion.")

    raw_path = resolve_safe_raw_dataset_path(raw_filename)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {raw_filename}")

    settings = get_settings()
    rows = _load_rows(raw_path)
    schema_report = inspect_schema(rows, task_type)
    if schema_report["missing_columns"]:
        raise ValueError(f"Missing required columns: {', '.join(schema_report['missing_columns'])}")

    file_checksum = _sha256_file(raw_path)
    dataset_version = DatasetVersion(
        source_id=source.id,
        dataset_name=dataset_name,
        version=version,
        source_version=source.source_version,
        task_type=task_type,
        total_records=len(rows),
        missing_value_rate=schema_report["missing_value_rate"],
        processing_config_version=settings.cleaning_config_version,
        cleaning_pipeline_version=settings.data_pipeline_version,
        checksum_sha256=file_checksum,
        created_by=actor_username,
    )

    seen_hashes: set[str] = set()
    accepted_records: list[DatasetRecord] = []
    quarantined_records: list[DatasetQuarantineRecord] = []
    duplicate_count = 0

    for idx, row in enumerate(rows, start=1):
        pii_findings = detect_pii_indicators(row)
        if pii_findings:
            quarantined_records.append(
                DatasetQuarantineRecord(
                    source_id=source.id,
                    raw_row_number=idx,
                    reason_code="pii_detected",
                    reason_detail=f"Blocked PII indicators: {', '.join(pii_findings[:5])}",
                    redacted_payload_json=redact_record_for_quarantine(row),
                )
            )
            continue

        valid, reason_code, reason_detail = validate_row(row, task_type, default_label_origin)
        if not valid:
            quarantined_records.append(
                DatasetQuarantineRecord(
                    source_id=source.id,
                    raw_row_number=idx,
                    reason_code=reason_code,
                    reason_detail=reason_detail,
                    redacted_payload_json=redact_record_for_quarantine(row),
                )
            )
            continue

        concept = normalize_text(row.get("title_or_concept") or row.get("question_text"))
        normalized_concept = normalize_medical_concept(concept)
        primary_text = normalize_text(
            row.get("symptoms_text") or row.get("description") or row.get("answer_text")
        )
        content_hash = compute_content_hash(task_type, normalized_concept, primary_text)

        if content_hash in seen_hashes:
            duplicate_count += 1
            quarantined_records.append(
                DatasetQuarantineRecord(
                    source_id=source.id,
                    raw_row_number=idx,
                    reason_code="duplicate_record",
                    reason_detail="Exact normalized duplicate within dataset.",
                    redacted_payload_json=redact_record_for_quarantine(row),
                    content_hash=content_hash,
                )
            )
            continue

        seen_hashes.add(content_hash)
        group_key = normalize_text(row.get("subject_group_key") or f"src{source.id}_{content_hash[:16]}")
        label_origin = normalize_text(row.get("label_origin") or default_label_origin).lower()

        accepted_records.append(
            DatasetRecord(
                source_id=source.id,
                external_record_ref=normalize_text(row.get("external_record_ref") or f"row_{idx}"),
                subject_group_key=group_key,
                task_type=task_type,
                label_origin=label_origin,
                title_or_concept=concept,
                normalized_concept=normalized_concept,
                symptoms_text=normalize_text(row.get("symptoms_text")) or None,
                description=normalize_text(row.get("description")) or None,
                question_text=normalize_text(row.get("question_text")) or None,
                answer_text=normalize_text(row.get("answer_text")) or None,
                duration=normalize_text(row.get("duration")) or None,
                severity=normalize_text(row.get("severity")).lower() or None,
                onset=normalize_text(row.get("onset")) or None,
                associated_symptoms=normalize_text(row.get("associated_symptoms")) or None,
                risk_factors=normalize_text(row.get("risk_factors")) or None,
                red_flags=normalize_text(row.get("red_flags")) or None,
                clinical_context=normalize_text(row.get("clinical_context")) or None,
                terminology_system=normalize_text(row.get("terminology_system")) or None,
                terminology_code=normalize_text(row.get("terminology_code")) or None,
                terminology_version=normalize_text(row.get("terminology_version")) or None,
                terminology_source=normalize_text(row.get("terminology_source")) or None,
                content_hash=content_hash,
                annotation_status="pending_annotation",
                is_synthetic=str(row.get("is_synthetic", "")).lower() in {"true", "1", "yes"},
            )
        )

    dataset_version.accepted_records = len(accepted_records)
    dataset_version.rejected_records = len(quarantined_records)
    dataset_version.duplicate_rate = round((duplicate_count / max(len(rows), 1)) * 100, 2)

    validated_path = settings.datasets_storage_dir / "validated" / f"{dataset_name}_v{version}.jsonl"
    report_path = settings.datasets_storage_dir / "reports" / f"{dataset_name}_v{version}_quality.json"

    try:
        session.add(dataset_version)
        session.flush()

        for rec in accepted_records:
            rec.dataset_version_id = dataset_version.id
            session.add(rec)
        for q_rec in quarantined_records:
            q_rec.dataset_version_id = dataset_version.id
            session.add(q_rec)

        with validated_path.open("w", encoding="utf-8") as handle:
            for rec in accepted_records:
                handle.write(
                    json.dumps(
                        {
                            "external_record_ref": rec.external_record_ref,
                            "subject_group_key": rec.subject_group_key,
                            "task_type": rec.task_type,
                            "label_origin": rec.label_origin,
                            "normalized_concept": rec.normalized_concept,
                            "symptoms_text": rec.symptoms_text,
                            "description": rec.description,
                            "content_hash": rec.content_hash,
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                )

        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset_name": dataset_name,
                    "version": version,
                    "total_records": dataset_version.total_records,
                    "accepted_records": dataset_version.accepted_records,
                    "rejected_records": dataset_version.rejected_records,
                    "missing_value_rate": dataset_version.missing_value_rate,
                    "duplicate_rate": dataset_version.duplicate_rate,
                    "checksum_sha256": file_checksum,
                },
                handle,
                indent=2,
            )

        dataset_version.artifact_path = str(validated_path)
        dataset_version.report_path = str(report_path)
        session.commit()
        session.refresh(dataset_version)
        return dataset_version
    except Exception:
        session.rollback()
        raise
