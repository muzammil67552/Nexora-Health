from typing import Protocol, TypedDict


class PredictionResult(TypedDict):
    disease: str
    confidence: float
    severity: str
    model_name: str


class ClinicalPredictorProtocol(Protocol):
    """Service boundary decoupling clinical API/controllers from ML inference implementations."""

    model_name: str

    def predict(self, symptoms_text: str) -> PredictionResult:
        """Return a structured disease prediction for the given symptom text."""
        ...
