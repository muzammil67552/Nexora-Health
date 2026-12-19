import csv
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

import joblib
from sqlmodel import Session, select

from app.ai_platform.guardrails import assess_clinical_safety
from app.ai_platform.registry import verify_artifact_integrity
from app.config import BASE_DIR, get_settings
from app.models.entities import AIModelVersion
from app.services.ai_interface import PredictionResult


logger = logging.getLogger(__name__)


SEVERITY_KEYWORDS = {
    "High": {"breathing", "chest pain", "confusion", "severe", "unconscious", "bleeding"},
    "Medium": {"fever", "pain", "vomiting", "weakness", "rash", "infection"},
}


class DiseasePredictor:
    model_name: str = "tfidf-voting-classifier-v1"
    model_version: str = "1.0.0"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.model: Any | None = None
        self.vectorizer: Any | None = None
        self.encoder: Any | None = None
        self.active_pipeline: Any | None = None
        self.active_transformer: dict[str, Any] | None = None
        self.active_model_version_id: int | None = None
        self.knowledge_base = self._load_knowledge_base()
        self._load_model()

    def _load_model(self) -> None:
        base_models_dir = (BASE_DIR / "ai_models").resolve()
        model_path = self.settings.model_path.resolve()
        vectorizer_path = self.settings.vectorizer_path.resolve()

        if model_path.parent != base_models_dir or vectorizer_path.parent != base_models_dir:
            logger.error("Rejected model artifact outside trusted ai_models directory.")
            return

        if model_path.exists() and vectorizer_path.exists():
            try:
                self.model = joblib.load(model_path)
                self.vectorizer = joblib.load(vectorizer_path)
                encoder_path = self.settings.encoder_path.resolve()
                if encoder_path.parent == base_models_dir and encoder_path.exists():
                    self.encoder = joblib.load(encoder_path)
            except Exception:
                logger.warning(
                    "Unable to load serialized ML artifacts; falling back to explicit rule-based fallback."
                )
                self.model = None
                self.vectorizer = None
                self.encoder = None

    def _clear_active_registry_models(self) -> None:
        self.active_pipeline = None
        self.active_transformer = None
        self.active_model_version_id = None
        self.model_name = "tfidf-voting-classifier-v1"
        self.model_version = "1.0.0"

    def _safe_extract_zip(self, zip_path: Path, target_dir: Path) -> None:
        target_resolved = target_dir.resolve()
        target_resolved.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_dest = (target_resolved / member.filename).resolve()
                if not member_dest.is_relative_to(target_resolved):
                    raise ValueError("Unsafe path inside model archive.")
            zf.extractall(target_resolved)

    def _load_transformer_bundle(self, zip_path: Path, active: AIModelVersion) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

        checksum_tag = (active.artifact_checksum or "unverified")[:12]
        unpacked_dir = (self.settings.ai_storage_dir / "artifacts" / "unpacked" / f"{active.id}_{checksum_tag}").resolve()
        if not (unpacked_dir / "label_map.json").exists():
            self._safe_extract_zip(zip_path, unpacked_dir)

        label_to_id = json.loads((unpacked_dir / "label_map.json").read_text(encoding="utf-8"))
        id_to_label = {int(idx): lbl for lbl, idx in label_to_id.items()}
        tokenizer = AutoTokenizer.from_pretrained(str(unpacked_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(unpacked_dir))
        model.eval()
        self.active_transformer = {
            "tokenizer": tokenizer,
            "model": model,
            "id_to_label": id_to_label,
            "torch": torch,
        }

    def reload_from_registry(self, session: Session) -> dict[str, Any]:
        """Load the active, approved AIModelVersion from protected artifact storage with checksum check."""
        active = session.exec(
            select(AIModelVersion).where(
                AIModelVersion.task_type == "clinical_classification",
                AIModelVersion.is_active == True,  # noqa: E712
                AIModelVersion.approval_status == "approved",
                AIModelVersion.status == "approved",
            )
        ).first()

        if not active or not active.artifact_path:
            self._clear_active_registry_models()
            return {"loaded_from_registry": False, "reason": "no_active_approved_model"}

        artifacts_dir = (self.settings.ai_storage_dir / "artifacts").resolve()
        artifact_path = Path(active.artifact_path).resolve()
        if artifact_path.parent != artifacts_dir:
            logger.error("Rejected active model artifact outside protected ai/artifacts directory.")
            self._clear_active_registry_models()
            return {"loaded_from_registry": False, "reason": "invalid_artifact_path"}

        if self.settings.ai_strict_checksum_verification and not verify_artifact_integrity(
            artifact_path, active.artifact_checksum
        ):
            logger.error("Checksum verification failed for active model_version_id=%s", active.id)
            self._clear_active_registry_models()
            return {"loaded_from_registry": False, "reason": "checksum_mismatch"}

        try:
            self._clear_active_registry_models()
            if active.framework == "transformers" and artifact_path.suffix.lower() == ".zip":
                self._load_transformer_bundle(artifact_path, active)
            else:
                self.active_pipeline = joblib.load(artifact_path)

            self.active_model_version_id = active.id
            self.model_name = active.name
            self.model_version = active.version
            return {
                "loaded_from_registry": True,
                "model_version_id": active.id,
                "model_name": active.name,
                "model_version": active.version,
                "framework": active.framework,
            }
        except Exception:
            logger.exception("Failed to load active approved model_version_id=%s", active.id)
            self._clear_active_registry_models()
            return {"loaded_from_registry": False, "reason": "artifact_load_error"}

    def _load_knowledge_base(self) -> list[dict[str, str]]:
        path = BASE_DIR / "datasets" / "symptoms.csv"
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def predict(
        self,
        symptoms_text: str,
        *,
        duration: str | None = None,
        allergies: str | None = None,
    ) -> PredictionResult:
        cleaned_text = (symptoms_text or "").strip()
        if len(cleaned_text) < 2:
            raise ValueError("symptoms_text must contain at least 2 characters.")

        text = cleaned_text.lower()
        if self.active_transformer is not None:
            torch = self.active_transformer["torch"]
            tokenizer = self.active_transformer["tokenizer"]
            model = self.active_transformer["model"]
            id_to_label = self.active_transformer["id_to_label"]
            encoded = tokenizer([cleaned_text], truncation=True, padding=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(model(**encoded).logits, dim=-1)[0]
                pred_idx = int(torch.argmax(probs).item())
                confidence = round(float(probs[pred_idx].item()) * 100, 2)
            disease = id_to_label.get(pred_idx, "General Viral Illness")
            active_model = self.model_name
            active_version = self.model_version
            active_version_id = self.active_model_version_id
            is_fallback = False
        elif self.active_pipeline is not None:
            disease = str(self.active_pipeline.predict([text])[0])
            probabilities = getattr(self.active_pipeline, "predict_proba", lambda _: [[0.72]])([text])[0]
            confidence = round(float(max(probabilities)) * 100, 2)
            active_model = self.model_name
            active_version = self.model_version
            active_version_id = self.active_model_version_id
            is_fallback = False
        elif self.model and self.vectorizer:
            features = self.vectorizer.transform([text])
            disease = str(self.model.predict(features)[0])
            probabilities = getattr(self.model, "predict_proba", lambda _: [[0.72]])(features)[0]
            confidence = round(float(max(probabilities)) * 100, 2)
            active_model = self.model_name
            active_version = self.model_version
            active_version_id = None
            is_fallback = False
        else:
            disease, confidence = self._rule_based_prediction(text)
            active_model = "rule-based-fallback-v1"
            active_version = "fallback-1.0.0"
            active_version_id = None
            is_fallback = True

        safety = assess_clinical_safety(
            symptoms_text=cleaned_text,
            confidence=confidence,
            duration=duration,
            allergies=allergies,
            is_fallback=is_fallback,
        )
        severity = self._severity(text, confidence)
        if safety["urgent_escalation_recommended"]:
            severity = "High"

        return {
            "disease": disease,
            "confidence": confidence,
            "severity": severity,
            "model_name": active_model,
            "model_version": active_version,
            "model_version_id": active_version_id,
            "is_fallback": is_fallback,
            "confidence_is_calibrated": safety["confidence_is_calibrated"],
            "requires_clinician_review": safety["requires_clinician_review"],
            "red_flags_detected": safety["red_flags_detected"],
            "urgent_escalation_recommended": safety["urgent_escalation_recommended"],
            "missing_information": safety["missing_information"],
            "uncertainty_note": safety["uncertainty_note"],
        }

    def _rule_based_prediction(self, text: str) -> tuple[str, float]:
        best_score = 0
        best_disease = "General Viral Illness"
        for row in self.knowledge_base:
            keywords = {item.strip().lower() for item in row["symptoms"].split("|")}
            score = sum(1 for keyword in keywords if keyword and keyword in text)
            if score > best_score:
                best_score = score
                best_disease = row["disease"]
        confidence = min(92.0, 48.0 + best_score * 14.0)
        return best_disease, confidence

    def _severity(self, text: str, confidence: float) -> str:
        for severity, words in SEVERITY_KEYWORDS.items():
            if any(word in text for word in words):
                return severity
        if confidence >= 85:
            return "Medium"
        return "Low"


predictor = DiseasePredictor()
