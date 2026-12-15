import html
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.config import get_settings
from app.models.entities import Patient, Prescription, SymptomRecord
from app.services.medical_service import medicines_from_json


def _safe_pdf_text(value: object) -> str:
    """Escape text for ReportLab Paragraph XML markup."""
    return html.escape(str(value if value is not None else "-"))


def resolve_safe_prescription_path(filename: str) -> Path:
    """Resolve a PDF filename safely inside the protected prescriptions storage directory."""
    settings = get_settings()
    base_dir = settings.prescriptions_dir.resolve()
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename or not safe_name.lower().endswith(".pdf"):
        raise ValueError("Invalid prescription filename.")
    candidate = (base_dir / safe_name).resolve()
    if candidate.parent != base_dir:
        raise ValueError("Path traversal detected.")
    return candidate


def generate_prescription_pdf(patient: Patient, symptom: SymptomRecord, prescription: Prescription) -> str:
    """Generate a prescription PDF in protected storage and return its authorized API download URL."""
    filename = f"prescription_{prescription.id}_{patient.id}.pdf"
    output_path = resolve_safe_prescription_path(filename)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, title="Nexora Health - Prescription Slip")
    styles = getSampleStyleSheet()
    medicines = medicines_from_json(prescription.medicines_json)

    content = [
        Paragraph("Nexora Health - Prescription Slip", styles["Title"]),
        Paragraph(datetime.now(timezone.utc).strftime("%d %b %Y, %I:%M %p UTC"), styles["Normal"]),
        Spacer(1, 14),
        _table(
            [
                ["Patient", str(patient.name), "Phone", str(patient.phone)],
                ["Age / Gender", f"{patient.age} / {patient.gender}", "Blood Group", patient.blood_group or "-"],
                [
                    "Height / Weight",
                    f"{patient.height or '-'} cm / {patient.weight or '-'} kg",
                    "Existing Diseases",
                    patient.existing_diseases or "-",
                ],
            ]
        ),
        Spacer(1, 14),
        Paragraph("Symptoms and AI Assessment", styles["Heading2"]),
        Paragraph(_safe_pdf_text(symptom.symptoms_text), styles["BodyText"]),
        Spacer(1, 8),
        _table(
            [
                ["Predicted disease", str(prescription.predicted_disease)],
                ["Confidence", f"{prescription.confidence}%"],
                ["Severity", str(prescription.severity)],
                ["Precautions", str(prescription.precautions)],
            ]
        ),
        Spacer(1, 14),
        Paragraph("Recommended Medicines", styles["Heading2"]),
        _table([["Medicine", "Dosage", "Diet / Rest"]] + [[m["name"], m["dosage"], m["diet"]] for m in medicines]),
        Spacer(1, 14),
        Paragraph(
            "This AI output is clinical decision-support only. A licensed clinician must review before treatment.",
            styles["Italic"],
        ),
    ]
    doc.build(content)
    return f"/api/prescriptions/{prescription.id}/download"


def generate_patient_report_pdf(
    patient: Patient,
    symptom: SymptomRecord | None,
    prescription: Prescription | None,
) -> Path:
    """Generate a patient OPD report PDF in protected storage and return its filesystem path."""
    filename = f"patient_report_{patient.id}.pdf"
    output_path = resolve_safe_prescription_path(filename)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, title="Nexora Health - Patient OPD Report")
    styles = getSampleStyleSheet()

    diagnosis_status = "Yes Diagnosed" if prescription else "Still Not Diagnosed"
    content = [
        Paragraph("Nexora Health - Patient Report", styles["Title"]),
        Paragraph(datetime.now(timezone.utc).strftime("%d %b %Y, %I:%M %p UTC"), styles["Normal"]),
        Spacer(1, 14),
        Paragraph("Registration Details", styles["Heading2"]),
        _table(
            [
                ["Patient ID", str(patient.id), "Status", diagnosis_status],
                ["Patient", str(patient.name), "Phone", str(patient.phone)],
                ["Age / Gender", f"{patient.age} / {patient.gender}", "Blood Group", patient.blood_group or "-"],
                [
                    "Height / Weight",
                    f"{patient.height or '-'} cm / {patient.weight or '-'} kg",
                    "Existing Diseases",
                    patient.existing_diseases or "-",
                ],
            ]
        ),
    ]

    if symptom and prescription:
        medicines = medicines_from_json(prescription.medicines_json)
        content.extend(
            [
                Spacer(1, 14),
                Paragraph("Latest Diagnosis", styles["Heading2"]),
                Paragraph(_safe_pdf_text(symptom.symptoms_text), styles["BodyText"]),
                Spacer(1, 8),
                _table(
                    [
                        ["Predicted disease", str(prescription.predicted_disease)],
                        ["Confidence", f"{prescription.confidence}%"],
                        ["Severity", str(prescription.severity)],
                        ["Precautions", str(prescription.precautions)],
                    ]
                ),
                Spacer(1, 14),
                Paragraph("Medicines", styles["Heading2"]),
                _table([["Medicine", "Dosage", "Diet / Rest"]] + [[m["name"], m["dosage"], m["diet"]] for m in medicines]),
            ]
        )
    else:
        content.extend(
            [
                Spacer(1, 14),
                Paragraph("Diagnosis", styles["Heading2"]),
                Paragraph("No AI OPD diagnosis has been generated for this patient yet.", styles["BodyText"]),
            ]
        )

    content.extend(
        [
            Spacer(1, 14),
            Paragraph("This report is generated from saved OPD registration and AI diagnosis records.", styles["Italic"]),
        ]
    )
    doc.build(content)
    return output_path


def _table(rows: list[list[str]]) -> Table:
    table = Table(rows, hAlign="LEFT", colWidths=[120, 170, 100, 140] if len(rows[0]) == 4 else None)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f2ff")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b9cce2")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table
