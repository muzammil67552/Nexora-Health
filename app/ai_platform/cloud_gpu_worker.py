"""Standalone Cloud GPU Fine-Tuning Worker for Nexora Health (Stage 2-3).

Designed to run independently on a cloud GPU node (e.g., T4/L4/A10G/A100) using an
exported, checksummed training bundle from `export_cloud_training_bundle()`.
Never imported by the FastAPI server so local CPU-only development requires no torch/CUDA.

Usage:
    python -m app.ai_platform.cloud_gpu_worker --bundle ./bundle --output ./output
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from app.ai_platform.evaluation import evaluate_classification_predictions


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle_integrity(bundle_dir: Path) -> dict[str, Any]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("manifest.json missing from training bundle.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename, expected_hash in manifest.get("checksums_sha256", {}).items():
        target = bundle_dir / filename
        if not target.exists():
            raise FileNotFoundError(f"Bundle file missing: {filename}")
        if _sha256_file(target) != expected_hash:
            raise ValueError(f"SHA-256 checksum mismatch for bundle file: {filename}")
    return manifest


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def run_cloud_finetuning(
    bundle_dir: Path,
    output_dir: Path,
    *,
    allow_cpu: bool = False,
    eval_test: bool = False,
) -> dict[str, Any]:
    """Fine-tune an encoder transformer (PubMedBERT / ClinicalBERT / DeBERTa) on an exported bundle."""
    import torch  # type: ignore
    from torch.utils.data import DataLoader, Dataset  # type: ignore
    from transformers import (  # type: ignore
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_scheduler,
    )

    manifest = verify_bundle_integrity(bundle_dir)
    config = json.loads((bundle_dir / "training_config.json").read_text(encoding="utf-8"))
    label_to_id: dict[str, int] = json.loads((bundle_dir / "label_map.json").read_text(encoding="utf-8"))
    id_to_label = {idx: lbl for lbl, idx in label_to_id.items()}

    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError("CUDA GPU not detected. Run on a cloud GPU or pass --allow-cpu for smoke testing.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.manual_seed(int(config.get("random_seed", 42)))

    train_rows = _load_jsonl(bundle_dir / "train.jsonl")
    val_rows = _load_jsonl(bundle_dir / "validation.jsonl")
    if len(train_rows) < 2 or not val_rows:
        raise ValueError("Bundle must contain non-empty train and validation splits.")

    model_name = config["model_architecture"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label_to_id)
    ).to(device)

    class _TextDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.encodings = tokenizer(
                [r["text"] for r in rows],
                truncation=True,
                padding=True,
                max_length=int(config.get("max_seq_length", 256)),
                return_tensors="pt",
            )
            self.labels = torch.tensor([int(r["label_id"]) for r in rows], dtype=torch.long)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            item = {k: v[idx] for k, v in self.encodings.items()}
            item["labels"] = self.labels[idx]
            return item

    batch_size = int(config.get("batch_size", 16))
    num_epochs = int(config.get("num_epochs", 3))
    train_loader = DataLoader(_TextDataset(train_rows), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_TextDataset(val_rows), batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 3e-5)))
    total_steps = max(len(train_loader) * num_epochs, 1)
    scheduler_name = config.get("scheduler", "linear")
    scheduler = (
        get_scheduler(scheduler_name, optimizer=optimizer, num_warmup_steps=0, num_training_steps=total_steps)
        if scheduler_name != "none"
        else None
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = output_dir / "model_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    def _evaluate_loader(loader: DataLoader, split_name: str) -> dict[str, Any]:
        model.eval()
        y_true: list[str] = []
        y_pred: list[str] = []
        y_prob_max: list[float] = []
        with torch.no_grad():
            for batch in loader:
                labels = batch["labels"].tolist()
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu()
                preds = torch.argmax(probs, dim=-1).tolist()
                max_probs = torch.max(probs, dim=-1).values.tolist()
                y_true.extend(id_to_label[i] for i in labels)
                y_pred.extend(id_to_label[i] for i in preds)
                y_prob_max.extend(float(p) for p in max_probs)
        return evaluate_classification_predictions(
            y_true=y_true,
            y_pred=y_pred,
            split_partition=split_name,
            y_prob_max=y_prob_max,
        )

    started = time.perf_counter()
    best_macro_f1 = -1.0
    best_val_metrics: dict[str, Any] = {}

    for _ in range(num_epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

        val_metrics = _evaluate_loader(val_loader, "validation")
        if val_metrics["macro_f1"] >= best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_val_metrics = val_metrics
            model.save_pretrained(weights_dir)
            tokenizer.save_pretrained(weights_dir)

    (weights_dir / "label_map.json").write_text(json.dumps(label_to_id, indent=2), encoding="utf-8")

    test_metrics = None
    if eval_test and (bundle_dir / "test.jsonl").exists():
        test_rows = _load_jsonl(bundle_dir / "test.jsonl")
        if test_rows:
            test_loader = DataLoader(_TextDataset(test_rows), batch_size=batch_size, shuffle=False)
            test_metrics = _evaluate_loader(test_loader, "test")

    archive_path = Path(shutil.make_archive(str(output_dir / manifest["experiment_code"]), "zip", weights_dir))
    artifact_checksum = _sha256_file(archive_path)

    result_summary = {
        "experiment_code": manifest["experiment_code"],
        "dataset_version_id": manifest["dataset_version_id"],
        "device": str(device),
        "duration_seconds": round(time.perf_counter() - started, 2),
        "artifact_archive": archive_path.name,
        "artifact_checksum_sha256": artifact_checksum,
        "evaluation": best_val_metrics,
        "test_evaluation": test_metrics,
    }
    (output_dir / "evaluation_report.json").write_text(
        json.dumps(result_summary, indent=2), encoding="utf-8"
    )
    return result_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Nexora Health Cloud GPU Fine-Tuning Worker")
    parser.add_argument("--bundle", required=True, type=Path, help="Path to exported training bundle")
    parser.add_argument("--output", required=True, type=Path, help="Path to save weights & evaluation report")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU execution for smoke checks")
    parser.add_argument("--eval-test", action="store_true", help="Also evaluate final model on test.jsonl")
    args = parser.parse_args()
    summary = run_cloud_finetuning(
        args.bundle,
        args.output,
        allow_cpu=args.allow_cpu,
        eval_test=args.eval_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
