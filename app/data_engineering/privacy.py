import json
import re
from typing import Any


DIRECT_IDENTIFIER_KEYS = {
    "name",
    "full_name",
    "patient_name",
    "phone",
    "phone_number",
    "mobile",
    "email",
    "email_address",
    "address",
    "street_address",
    "national_id",
    "ssn",
    "cnic",
    "passport",
    "mrn",
}

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def detect_pii_indicators(row: dict[str, Any]) -> list[str]:
    """Detect direct identifier columns or embedded PII patterns in a raw dataset row."""
    findings: list[str] = []
    for key, value in row.items():
        norm_key = str(key).strip().lower()
        if norm_key in DIRECT_IDENTIFIER_KEYS and str(value or "").strip():
            findings.append(f"direct_identifier_column:{norm_key}")
            continue
        text = str(value or "")
        if EMAIL_PATTERN.search(text):
            findings.append(f"email_pattern:{norm_key}")
        if PHONE_PATTERN.search(text):
            findings.append(f"phone_pattern:{norm_key}")
        if SSN_PATTERN.search(text):
            findings.append(f"national_id_pattern:{norm_key}")
    return findings


def redact_record_for_quarantine(row: dict[str, Any]) -> str:
    """Return a JSON string with direct identifiers and PII patterns redacted for safe quarantine storage."""
    redacted: dict[str, str] = {}
    for key, value in row.items():
        norm_key = str(key).strip().lower()
        if norm_key in DIRECT_IDENTIFIER_KEYS:
            redacted[str(key)] = "[REDACTED_IDENTIFIER]"
            continue
        text = str(value or "")
        text = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        text = PHONE_PATTERN.sub("[REDACTED_PHONE]", text)
        text = SSN_PATTERN.sub("[REDACTED_ID]", text)
        redacted[str(key)] = text[:200]
    return json.dumps(redacted, ensure_ascii=True)
