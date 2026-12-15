import csv
from pathlib import Path
from typing import Any

import joblib

from app.config import BASE_DIR, get_settings
from app.services.ai_interface import PredictionResult


SEVERITY_KEYWORDS = {
    "High": {"breathing", "chest pain", "confusion", "severe", "unconscious", "bleeding"},
    "Medium": {"fever", "pain", "vomiting", "weakness", "rash", "infection"},
}


class DiseasePredictor:
    model_name: str = "tfidf-voting-classifier-v1"

    def __init__(self) -> None:
        self.settings = get_settings()
        self.model: Any | None = None
        self.vectorizer: Any | None = None
        self.encoder: Any | None = None
        self.knowledge_base = self._load_knowledge_base()
        self._load_model()

    def _load_model(self) -> None:
        if self.settings.model_path.exists() and self.settings.vectorizer_path.exists():
            self.model = joblib.load(self.settings.model_path)
            self.vectorizer = joblib.load(self.settings.vectorizer_path)
            if self.settings.encoder_path.exists():
                self.encoder = joblib.load(self.settings.encoder_path)

    def _load_knowledge_base(self) -> list[dict[str, str]]:
        path = BASE_DIR / "datasets" / "symptoms.csv"
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def predict(self, symptoms_text: str) -> PredictionResult:
        text = symptoms_text.lower()
        if self.model and self.vectorizer:
            features = self.vectorizer.transform([text])
            disease = self.model.predict(features)[0]
            probabilities = getattr(self.model, "predict_proba", lambda _: [[0.72]])(features)[0]
            confidence = round(float(max(probabilities)) * 100, 2)
            active_model = self.model_name
        else:
            disease, confidence = self._rule_based_prediction(text)
            active_model = "rule-based-fallback-v1"

        return {
            "disease": disease,
            "confidence": confidence,
            "severity": self._severity(text, confidence),
            "model_name": active_model,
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
