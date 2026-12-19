import json
import time
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sqlmodel import Session

from app.ai_platform.config_schema import TrainingConfig
from app.ai_platform.dataset_loader import load_approved_dataset_partitions
from app.ai_platform.evaluation import evaluate_classification_predictions
from app.ai_platform.registry import compute_artifact_sha256, resolve_safe_model_artifact_path
from app.ai_platform.training_engine import (
    CheckpointManager,
    DataPreparationPipeline,
    ExperimentTracker,
)
from app.models.entities import AIModelVersion, EvaluationReport, TrainingExperiment


def _build_baseline_pipeline(random_seed: int) -> Pipeline:
    """Build a CPU-friendly TF-IDF + soft-voting baseline pipeline."""
    classifier = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=100, random_state=random_seed)),
            ("lr", LogisticRegression(max_iter=1000, random_state=random_seed)),
            ("nb", MultinomialNB()),
        ],
        voting="soft",
    )
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", classifier),
        ]
    )


def run_stage1_baseline_experiment(
    session: Session,
    *,
    experiment: TrainingExperiment,
    actor_username: str,
) -> dict[str, Any]:
    """Train a Stage 1 baseline on approved train split, evaluate on validation/test, and register candidate."""
    config = TrainingConfig.model_validate_json(experiment.config_json)
    if config.model_family != "traditional_ml":
        raise ValueError("Stage 1 baseline trainer only supports model_family='traditional_ml'.")

    tracker = ExperimentTracker()
    tracker.mark_status(session, experiment, "training")
    started = time.perf_counter()

    try:
        partitions = load_approved_dataset_partitions(
            session,
            dataset_version_id=config.dataset_version_id,
            allowed_label_origins=config.allowed_label_origins,
            include_synthetic=config.include_synthetic,
        )
        prepared = DataPreparationPipeline().prepare(partitions, config)
        train_rows = prepared["splits"]["train"]
        eval_split_name = "validation" if prepared["splits"]["validation"] else "test"
        eval_rows = prepared["splits"][eval_split_name]

        if len(train_rows) < 2:
            raise ValueError("At least 2 approved training records are required.")
        if not eval_rows:
            raise ValueError("An isolated 'validation' or 'test' split is required for evaluation.")

        x_train = [row["text"] for row in train_rows]
        y_train = [row["label"] for row in train_rows]
        if len(set(y_train)) < 2:
            raise ValueError("Training split must contain at least 2 distinct label classes.")

        pipeline = _build_baseline_pipeline(config.random_seed)
        pipeline.fit(x_train, y_train)

        x_eval = [row["text"] for row in eval_rows]
        y_eval = [row["label"] for row in eval_rows]
        y_pred = [str(p) for p in pipeline.predict(x_eval)]
        y_prob_max = [float(max(probs)) for probs in pipeline.predict_proba(x_eval)]

        eval_metrics = evaluate_classification_predictions(
            y_true=y_eval,
            y_pred=y_pred,
            split_partition=eval_split_name,
            y_prob_max=y_prob_max,
        )

        artifact_filename = f"{experiment.experiment_code}.joblib"
        artifact_path = resolve_safe_model_artifact_path(artifact_filename)
        joblib.dump(pipeline, artifact_path)
        checksum = compute_artifact_sha256(artifact_path)

        duration_seconds = round(time.perf_counter() - started, 3)
        experiment.artifact_path = str(artifact_path)
        tracker.mark_status(
            session,
            experiment,
            "completed",
            duration_seconds=duration_seconds,
            metrics={
                "eval_split": eval_split_name,
                "accuracy": eval_metrics["accuracy"],
                "macro_f1": eval_metrics["macro_f1"],
                "weighted_f1": eval_metrics["weighted_f1"],
                "brier_score": eval_metrics["brier_score"],
            },
        )

        if experiment.checkpoint_dir:
            from pathlib import Path

            CheckpointManager().save_metadata(
                Path(experiment.checkpoint_dir),
                {
                    "experiment_code": experiment.experiment_code,
                    "artifact_filename": artifact_filename,
                    "checksum_sha256": checksum,
                    "dataset_version_id": config.dataset_version_id,
                    "duration_seconds": duration_seconds,
                },
            )

        model_version = AIModelVersion(
            name=config.model_identifier,
            version=experiment.experiment_code,
            framework="scikit-learn",
            model_family=config.model_family,
            architecture=config.model_architecture,
            task_type=config.task_type,
            artifact_path=str(artifact_path),
            artifact_checksum=checksum,
            experiment_id=experiment.id,
            dataset_version_id=config.dataset_version_id,
            status="candidate",
            approval_status="pending_review",
            is_active=False,
            metrics_json=json.dumps(eval_metrics, ensure_ascii=True),
        )
        session.add(model_version)
        session.flush()

        report = EvaluationReport(
            model_version_id=model_version.id,
            experiment_id=experiment.id,
            dataset_version_id=config.dataset_version_id,
            split_partition=eval_split_name,
            accuracy=eval_metrics["accuracy"],
            macro_f1=eval_metrics["macro_f1"],
            weighted_f1=eval_metrics["weighted_f1"],
            brier_score=eval_metrics["brier_score"],
            red_flag_recall=eval_metrics["red_flag_recall"],
            metrics_json=json.dumps(eval_metrics, ensure_ascii=True),
            clinician_reviewed=False,
        )
        session.add(report)
        session.commit()
        session.refresh(model_version)
        session.refresh(report)

        return {
            "experiment_id": experiment.id,
            "model_version_id": model_version.id,
            "evaluation_report_id": report.id,
            "eval_split": eval_split_name,
            "accuracy": eval_metrics["accuracy"],
            "macro_f1": eval_metrics["macro_f1"],
            "artifact_checksum": checksum,
            "status": "candidate_pending_review",
        }
    except Exception:
        session.rollback()
        tracker.mark_status(session, experiment, "failed")
        raise
