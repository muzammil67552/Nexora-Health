import hashlib
import json
from pathlib import Path
from typing import Any

from sqlmodel import Session

from app.ai_platform.config_schema import TrainingConfig
from app.ai_platform.dataset_loader import load_approved_dataset_partitions
from app.ai_platform.training_engine import DataPreparationPipeline
from app.config import get_settings
from app.models.entities import TrainingExperiment


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_cloud_training_bundle(
    session: Session,
    *,
    experiment: TrainingExperiment,
) -> dict[str, Any]:
    """Export an approved, non-PII, checksummed training bundle for decoupled cloud GPU training."""
    config = TrainingConfig.model_validate_json(experiment.config_json)
    partitions = load_approved_dataset_partitions(
        session,
        dataset_version_id=config.dataset_version_id,
        allowed_label_origins=config.allowed_label_origins,
        include_synthetic=config.include_synthetic,
    )
    prepared = DataPreparationPipeline().prepare(partitions, config)

    settings = get_settings()
    bundle_dir = (settings.ai_storage_dir / "experiments" / f"{experiment.experiment_code}_bundle").resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    checksums: dict[str, str] = {}
    split_counts: dict[str, int] = {}

    for split_name in ("train", "validation", "test"):
        split_file = bundle_dir / f"{split_name}.jsonl"
        rows = prepared["splits"][split_name]
        split_counts[split_name] = len(rows)
        with split_file.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        checksums[split_file.name] = _sha256_file(split_file)

    label_map_file = bundle_dir / "label_map.json"
    with label_map_file.open("w", encoding="utf-8") as handle:
        json.dump(prepared["label_to_id"], handle, indent=2)
    checksums[label_map_file.name] = _sha256_file(label_map_file)

    config_file = bundle_dir / "training_config.json"
    config_file.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    checksums[config_file.name] = _sha256_file(config_file)

    manifest = {
        "experiment_code": experiment.experiment_code,
        "dataset_version_id": config.dataset_version_id,
        "model_family": config.model_family,
        "model_architecture": config.model_architecture,
        "task_type": config.task_type,
        "split_counts": split_counts,
        "checksums_sha256": checksums,
    }
    manifest_file = bundle_dir / "manifest.json"
    with manifest_file.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return {
        "experiment_code": experiment.experiment_code,
        "bundle_dir": str(bundle_dir),
        "split_counts": split_counts,
        "manifest_path": str(manifest_file),
    }
