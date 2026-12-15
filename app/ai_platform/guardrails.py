from typing import Any


EMERGENCY_RED_FLAGS = {
    "chest pain",
    "shortness of breath",
    "breathing difficulty",
    "unconscious",
    "severe bleeding",
    "confusion",
    "sudden weakness",
    "blue lips",
}


def assess_clinical_safety(
    *,
    symptoms_text: str,
    confidence: float,
    duration: str | None = None,
    allergies: str | None = None,
    is_fallback: bool = False,
) -> dict[str, Any]:
    """Generate clinical decision-support guardrails (uncertainty, missing info, red-flag escalation)."""
    lowered = symptoms_text.lower()
    red_flags = sorted(flag for flag in EMERGENCY_RED_FLAGS if flag in lowered)

    missing_info: list[str] = []
    if not (duration or "").strip():
        missing_info.append("symptom_duration")
    if not (allergies or "").strip():
        missing_info.append("allergy_history")

    if is_fallback:
        uncertainty_note = (
            "Rule-based fallback model used (not an approved trained clinical model). "
            "Confidence is heuristic and requires clinician review."
        )
    elif confidence < 65.0:
        uncertainty_note = (
            "Low model confidence; output is non-diagnostic decision support and requires clinician evaluation."
        )
    else:
        uncertainty_note = (
            "Model confidence is not a calibrated clinical probability; licensed clinician review is required."
        )

    return {
        "requires_clinician_review": True,
        "confidence_is_calibrated": False,
        "red_flags_detected": red_flags,
        "urgent_escalation_recommended": len(red_flags) > 0,
        "missing_information": missing_info,
        "uncertainty_note": uncertainty_note,
    }
