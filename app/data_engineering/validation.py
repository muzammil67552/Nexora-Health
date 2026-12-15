from typing import Any


TASK_REQUIRED_FIELDS: dict[str, set[str]] = {
    "symptom_understanding": {"title_or_concept", "symptoms_text"},
    "disease_knowledge": {"title_or_concept", "description"},
    "clinical_qa": {"question_text", "answer_text"},
    "clinical_case": {"title_or_concept", "symptoms_text"},
    "terminology_mapping": {"title_or_concept", "terminology_system", "terminology_code"},
}

VALID_LABEL_ORIGINS = {
    "patient_reported",
    "machine_predicted",
    "clinician_reviewed",
    "confirmed_diagnosis",
    "historical_condition",
}

VALID_SEVERITIES = {"", "low", "medium", "high", "critical"}
ALLOWED_TERMINOLOGY_SYSTEMS = {"", "SNOMED CT", "ICD-10", "ICD-11", "LOINC", "RxNorm"}


def inspect_schema(rows: list[dict[str, Any]], task_type: str) -> dict[str, Any]:
    """Inspect dataset columns, missing-value rates, and required schema compliance."""
    required = TASK_REQUIRED_FIELDS.get(task_type, set())
    columns = sorted({str(k).strip() for row in rows for k in row.keys()})
    missing_columns = sorted(required - set(columns))

    total_cells = len(rows) * max(len(columns), 1)
    empty_cells = sum(
        1 for row in rows for col in columns if not str(row.get(col, "") or "").strip()
    )
    missing_value_rate = round((empty_cells / total_cells) * 100, 2) if total_cells else 0.0

    return {
        "columns": columns,
        "required_columns": sorted(required),
        "missing_columns": missing_columns,
        "row_count": len(rows),
        "missing_value_rate": missing_value_rate,
    }


def validate_row(
    row: dict[str, Any],
    task_type: str,
    default_label_origin: str,
) -> tuple[bool, str, str]:
    """Validate a single row against task schema, label origin, severity, and terminology rules."""
    required = TASK_REQUIRED_FIELDS.get(task_type, set())
    for field in required:
        if not str(row.get(field, "") or "").strip():
            return False, "missing_required_field", f"Missing required field '{field}'."

    label_origin = str(row.get("label_origin") or default_label_origin).strip().lower()
    if label_origin not in VALID_LABEL_ORIGINS:
        return False, "invalid_label_origin", f"Unsupported label_origin '{label_origin}'."

    severity = str(row.get("severity") or "").strip().lower()
    if severity not in VALID_SEVERITIES:
        return False, "invalid_type", f"Unsupported severity '{severity}'."

    term_system = str(row.get("terminology_system") or "").strip()
    term_code = str(row.get("terminology_code") or "").strip()
    if term_system and term_system not in ALLOWED_TERMINOLOGY_SYSTEMS:
        return False, "invalid_type", f"Unsupported terminology_system '{term_system}'."
    if term_code and not term_system:
        return False, "schema_mismatch", "terminology_code provided without terminology_system."

    return True, "ok", ""
