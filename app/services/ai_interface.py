from typing import NotRequired, Protocol, TypedDict


class PredictionResult(TypedDict):
    disease: str
    confidence: float
    severity: str
    model_name: str
    model_version: NotRequired[str]
    model_version_id: NotRequired[int | None]
    is_fallback: NotRequired[bool]
    confidence_is_calibrated: NotRequired[bool]
    requires_clinician_review: NotRequired[bool]
    red_flags_detected: NotRequired[list[str]]
    urgent_escalation_recommended: NotRequired[bool]
    missing_information: NotRequired[list[str]]
    uncertainty_note: NotRequired[str]


class ClinicalPredictorProtocol(Protocol):
    """Service boundary decoupling clinical API/controllers from ML inference implementations."""

    model_name: str
    model_version: str

    def predict(self, symptoms_text: str) -> PredictionResult:
        """Return a structured decision-support prediction for the given symptom text."""
        ...
