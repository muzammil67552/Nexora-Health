from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.config import get_settings
from app.models.entities import Patient, Prescription, SymptomRecord
from app.services.medical_service import medicines_from_json


def generate_prescription_pdf(patient: Patient, symptom: SymptomRecord, prescription: Prescription) -> str:
    settings = get_settings()
    filename = f"prescription_{prescription.id}_{patient.id}.pdf"
    output_path = settings.prescriptions_dir / filename
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, title="AI OPD Prescription")
    styles = getSampleStyleSheet()
    medicines = medicines_from_json(prescription.medicines_json)

    content = [
        Paragraph("AI OPD Assistant - Prescription Slip", styles["Title"]),
        Paragraph(datetime.utcnow().strftime("%d %b %Y, %I:%M %p UTC"), styles["Normal"]),
        Spacer(1, 14),
        _table(
            [
                ["Patient", patient.name, "Phone", patient.phone],
                ["Age / Gender", f"{patient.age} / {patient.gender}", "Blood Group", patient.blood_group or "-"],
                ["Height / Weight", f"{patient.height or '-'} cm / {patient.weight or '-'} kg", "Existing Diseases", patient.existing_diseases or "-"],
            ]
        ),
        Spacer(1, 14),
        Paragraph("Symptoms and AI Assessment", styles["Heading2"]),
        Paragraph(symptom.symptoms_text, styles["BodyText"]),
        Spacer(1, 8),
        _table(
            [
                ["Predicted disease", prescription.predicted_disease],
                ["Confidence", f"{prescription.confidence}%"],
                ["Severity", prescription.severity],
                ["Precautions", prescription.precautions],
            ]
        ),
        Spacer(1, 14),
        Paragraph("Recommended Medicines", styles["Heading2"]),
        _table([["Medicine", "Dosage", "Diet / Rest"]] + [[m["name"], m["dosage"], m["diet"]] for m in medicines]),
        Spacer(1, 14),
        Paragraph("This AI prescription is decision-support only. A licensed doctor must review before treatment.", styles["Italic"]),
    ]
    doc.build(content)
    return f"/static/prescriptions/{filename}"


def generate_patient_report_pdf(
    patient: Patient,
    symptom: SymptomRecord | None,
    prescription: Prescription | None,
) -> str:
    settings = get_settings()
    filename = f"patient_report_{patient.id}.pdf"
    output_path = settings.prescriptions_dir / filename
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, title="Patient OPD Report")
    styles = getSampleStyleSheet()

    diagnosis_status = "Yes Diagnosed" if prescription else "Still Not Diagnosed"
    content = [
        Paragraph("AI OPD Assistant - Patient Report", styles["Title"]),
        Paragraph(datetime.utcnow().strftime("%d %b %Y, %I:%M %p UTC"), styles["Normal"]),
        Spacer(1, 14),
        Paragraph("Registration Details", styles["Heading2"]),
        _table(
            [
                ["Patient ID", str(patient.id), "Status", diagnosis_status],
                ["Patient", patient.name, "Phone", patient.phone],
                ["Age / Gender", f"{patient.age} / {patient.gender}", "Blood Group", patient.blood_group or "-"],
                ["Height / Weight", f"{patient.height or '-'} cm / {patient.weight or '-'} kg", "Existing Diseases", patient.existing_diseases or "-"],
            ]
        ),
    ]

    if symptom and prescription:
        medicines = medicines_from_json(prescription.medicines_json)
        content.extend(
            [
                Spacer(1, 14),
                Paragraph("Latest Diagnosis", styles["Heading2"]),
                Paragraph(symptom.symptoms_text, styles["BodyText"]),
                Spacer(1, 8),
                _table(
                    [
                        ["Predicted disease", prescription.predicted_disease],
                        ["Confidence", f"{prescription.confidence}%"],
                        ["Severity", prescription.severity],
                        ["Precautions", prescription.precautions],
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
    return f"/static/prescriptions/{filename}"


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
