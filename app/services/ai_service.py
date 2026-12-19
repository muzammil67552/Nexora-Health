import csv
import logging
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
            self.active_pipeline = None
            self.active_model_version_id = None
            self.model_name = "tfidf-voting-classifier-v1"
            self.model_version = "1.0.0"
            return {"loaded_from_registry": False, "reason": "no_active_approved_model"}

        artifacts_dir = (self.settings.ai_storage_dir / "artifacts").resolve()
        artifact_path = Path(active.artifact_path).resolve()
        if artifact_path.parent != artifacts_dir:
            logger.error("Rejected active model artifact outside protected ai/artifacts directory.")
            self.active_pipeline = None
            self.active_model_version_id = None
            return {"loaded_from_registry": False, "reason": "invalid_artifact_path"}

        if self.settings.ai_strict_checksum_verification and not verify_artifact_integrity(
            artifact_path, active.artifact_checksum
        ):
            logger.error("Checksum verification failed for active model_version_id=%s", active.id)
            self.active_pipeline = None
            self.active_model_version_id = None
            return {"loaded_from_registry": False, "reason": "checksum_mismatch"}

        try:
            self.active_pipeline = joblib.load(artifact_path)
            self.active_model_version_id = active.id
            self.model_name = active.name
            self.model_version = active.version
            return {
                "loaded_from_registry": True,
                "model_version_id": active.id,
                "model_name": active.name,
                "model_version": active.version,
            }
        except Exception:
            logger.exception("Failed to load active approved model_version_id=%s", active.id)
            self.active_pipeline = None
            self.active_model_version_id = None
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
        if self.active_pipeline is not None:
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
