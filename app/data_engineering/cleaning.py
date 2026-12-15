import hashlib
import re
from typing import Any


# Explicitly documented, meaning-preserving concept normalizations only.
# Never equates medically distinct diagnoses or unverified clinical terms.
CONTROLLED_CONCEPT_MAP: dict[str, str] = {
    "common cold": "Common Cold",
    "flu": "Influenza",
    "influenza": "Influenza",
    "uti": "Urinary Tract Infection",
    "urinary tract infection": "Urinary Tract Infection",
    "high blood pressure": "Hypertension",
    "hypertension": "Hypertension",
}


def normalize_text(value: Any) -> str:
    """Normalize whitespace and strip ASCII control characters without altering clinical meaning."""
    if value is None:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(value))
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_medical_concept(concept: str) -> str:
    """Map known exact abbreviations/synonyms via the controlled concept map; otherwise title-trim."""
    cleaned = normalize_text(concept)
    if not cleaned:
        return ""
    return CONTROLLED_CONCEPT_MAP.get(cleaned.lower(), cleaned)


def compute_content_hash(task_type: str, concept: str, primary_text: str) -> str:
    """Compute deterministic SHA-256 hash of normalized record content for duplicate detection."""
    payload = f"{task_type.lower()}|{concept.lower()}|{primary_text.lower()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def token_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute token-level Jaccard similarity for near-duplicate detection."""
    tokens_a = set(re.findall(r"[a-z0-9]+", text_a.lower()))
    tokens_b = set(re.findall(r"[a-z0-9]+", text_b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
