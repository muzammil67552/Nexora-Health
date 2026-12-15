import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from sqlmodel import Session

from app.ai_platform.config_schema import TrainingConfig
from app.config import get_settings
from app.models.entities import DatasetRecord, TrainingExperiment


def resolve_compute_device(requested_device: str) -> str:
    """Resolve compute device safely without assuming CUDA/NVIDIA GPU availability."""
    if requested_device == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore

        if requested_device in {"cuda", "auto"} and torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    if requested_device == "cuda":
        raise RuntimeError("CUDA requested but no CUDA-capable GPU/PyTorch runtime is available.")
    return "cpu"


class DataPreparationPipeline:
    """Prepare tokenized/encoded samples from approved DatasetRecord partitions."""

    def prepare(self, partitions: dict[str, list[DatasetRecord]], config: TrainingConfig) -> dict[str, Any]:
        labels = sorted(
            {
                rec.normalized_concept
                for part in partitions.values()
                for rec in part
                if rec.normalized_concept
            }
        )
        label_to_id = {label: idx for idx, label in enumerate(labels)}

        prepared: dict[str, list[dict[str, Any]]] = {}
        for split_name, records in partitions.items():
            prepared[split_name] = [
                {
                    "record_id": rec.id,
                    "text": rec.symptoms_text or rec.description or rec.question_text or "",
                    "label": rec.normalized_concept,
                    "label_id": label_to_id.get(rec.normalized_concept, -1),
                    "label_origin": rec.label_origin,
                    "is_synthetic": rec.is_synthetic,
                }
                for rec in records
            ]
        return {"label_to_id": label_to_id, "splits": prepared}


class TrainingEngineProtocol(Protocol):
    """Framework-agnostic training engine boundary (scikit-learn / PyTorch / HuggingFace)."""

    def prepare_run(self, config: TrainingConfig, prepared_data: dict[str, Any]) -> dict[str, Any]:
        ...


class CheckpointManager:
    """Manage training checkpoint directories and metadata under protected storage."""

    def create_checkpoint_dir(self, experiment_code: str) -> Path:
        settings = get_settings()
        ckpt_dir = (settings.ai_storage_dir / "checkpoints" / experiment_code).resolve()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        return ckpt_dir

    def save_metadata(self, ckpt_dir: Path, metadata: dict[str, Any]) -> Path:
        meta_path = ckpt_dir / "checkpoint_meta.json"
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        return meta_path


class ExperimentTracker:
    """Persist and update TrainingExperiment records without fabricating metrics."""

    def create_experiment(
        self,
        session: Session,
        *,
        config: TrainingConfig,
        actor_username: str,
    ) -> TrainingExperiment:
        ckpt_dir = CheckpointManager().create_checkpoint_dir(config.experiment_code)
        experiment = TrainingExperiment(
            experiment_code=config.experiment_code,
            name=config.name,
            task_type=config.task_type,
            model_family=config.model_family,
            model_architecture=config.model_architecture,
            dataset_version_id=config.dataset_version_id,
            config_json=config.model_dump_json(),
            device_target=config.device,
            status="created",
            checkpoint_dir=str(ckpt_dir),
            created_by=actor_username,
        )
        session.add(experiment)
        session.commit()
        session.refresh(experiment)
        return experiment

    def mark_status(
        self,
        session: Session,
        experiment: TrainingExperiment,
        status: str,
        *,
        duration_seconds: float | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> TrainingExperiment:
        experiment.status = status
        experiment.updated_at = datetime.now(timezone.utc)
        if duration_seconds is not None:
            experiment.duration_seconds = duration_seconds
        if metrics is not None:
            experiment.metrics_json = json.dumps(metrics, ensure_ascii=True)
        session.add(experiment)
        session.commit()
        session.refresh(experiment)
        return experiment
