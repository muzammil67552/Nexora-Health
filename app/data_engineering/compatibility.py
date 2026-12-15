import csv
from typing import Any

from app.config import BASE_DIR


def audit_legacy_datasets() -> dict[str, Any]:
    """Non-destructive quality & governance audit of existing app/datasets/*.csv files."""
    datasets_dir = BASE_DIR / "datasets"
    findings: dict[str, Any] = {}

    for filename in ("symptoms.csv", "disease.csv", "medicine.csv"):
        path = datasets_dir / filename
        if not path.exists():
            findings[filename] = {"exists": False}
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        findings[filename] = {
            "exists": True,
            "row_count": len(rows),
            "columns": list(rows[0].keys()) if rows else [],
            "clinically_validated": False,
            "governance_gaps": [
                "Missing DatasetSource provenance and license metadata",
                "Missing clinician review/approval timestamps",
                "Missing standardized terminology codes (ICD-10/SNOMED CT/RxNorm)",
                "Not suitable as standalone clinical ground truth without medical review",
            ],
            "compatibility_status": "preserved_for_existing_predictor_and_seeding",
        }
    return findings
