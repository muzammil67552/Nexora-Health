
import json
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_brier_score(y_true_binary: list[int], y_prob: list[float]) -> float | None:
    """Compute Brier score for probability calibration when binary probabilities are provided."""
    if not y_true_binary or len(y_true_binary) != len(y_prob):
        return None
    sq_errors = [(float(y) - float(p)) ** 2 for y, p in zip(y_true_binary, y_prob)]
    return round(sum(sq_errors) / len(sq_errors), 4)


def evaluate_classification_predictions(
    *,
    y_true: list[str],
    y_pred: list[str],
    split_partition: str,
    y_prob_max: list[float] | None = None,
    red_flag_labels: set[str] | None = None,
) -> dict[str, Any]:
    """Compute multi-metric clinical & ML evaluation on isolated validation/test splits only."""
    if split_partition not in {"validation", "test"}:
        raise ValueError("Evaluation is strictly restricted to 'validation' or 'test' partitions.")
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    labels = sorted(set(y_true) | set(y_pred))
    accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
    macro_f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    weighted_f1 = round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4)
    macro_precision = round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4)
    macro_recall = round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4)

    per_class = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    red_flag_recall = None
    if red_flag_labels:
        rf_indices = [i for i, lbl in enumerate(y_true) if lbl in red_flag_labels]
        if rf_indices:
            rf_hits = sum(1 for i in rf_indices if y_pred[i] == y_true[i])
            red_flag_recall = round(rf_hits / len(rf_indices), 4)

    brier = None
    confidence_summary = None
    if y_prob_max and len(y_prob_max) == len(y_true):
        correct_flags = [1 if yt == yp else 0 for yt, yp in zip(y_true, y_pred)]
        brier = compute_brier_score(correct_flags, y_prob_max)
        confidence_summary = {
            "min": round(min(y_prob_max), 4),
            "max": round(max(y_prob_max), 4),
            "mean": round(sum(y_prob_max) / len(y_prob_max), 4),
        }

    return {
        "split_partition": split_partition,
        "sample_count": len(y_true),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "brier_score": brier,
        "red_flag_recall": red_flag_recall,
        "confidence_distribution": confidence_summary,
        "labels": labels,
        "confusion_matrix": cm,
        "per_class_report_json": json.dumps(per_class, ensure_ascii=True),
        "clinically_validated": False,
    }
