"""Initial Nexora Health schema for PostgreSQL and SQLite

Revision ID: 20261215_0001
Revises:
Create Date: 2026-12-15

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261215_0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "patient",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("gender", sa.String(length=30), nullable=False),
        sa.Column("weight", sa.Float(), nullable=True),
        sa.Column("height", sa.Float(), nullable=True),
        sa.Column("phone", sa.String(length=30), nullable=False),
        sa.Column("existing_diseases", sa.String(length=500), nullable=True),
        sa.Column("blood_group", sa.String(length=10), nullable=True),
        sa.Column("status", sa.String(length=30), nullable=False, server_default="active"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("phone"),
    )
    op.create_index("ix_patient_name", "patient", ["name"], unique=False)
    op.create_index("ix_patient_phone", "patient", ["phone"], unique=True)
    op.create_index("ix_patient_status", "patient", ["status"], unique=False)
    op.create_index("ix_patient_created_at", "patient", ["created_at"], unique=False)

    op.create_table(
        "medicine",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("disease", sa.String(length=120), nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("dosage", sa.String(length=240), nullable=False),
        sa.Column("precautions", sa.String(length=500), nullable=False),
        sa.Column("diet", sa.String(length=300), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_medicine_disease", "medicine", ["disease"], unique=False)

    op.create_table(
        "adminuser",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("username", sa.String(length=120), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=40), nullable=False, server_default="admin"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("username"),
    )
    op.create_index("ix_adminuser_username", "adminuser", ["username"], unique=True)
    op.create_index("ix_adminuser_role", "adminuser", ["role"], unique=False)

    op.create_table(
        "symptomrecord",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("patient_id", sa.Integer(), nullable=False),
        sa.Column("symptoms_text", sa.String(length=2000), nullable=False),
        sa.Column("duration", sa.String(length=120), nullable=True),
        sa.Column("fever", sa.Boolean(), nullable=False),
        sa.Column("cough", sa.Boolean(), nullable=False),
        sa.Column("pain", sa.String(length=240), nullable=True),
        sa.Column("allergies", sa.String(length=240), nullable=True),
        sa.Column("previous_history", sa.String(length=500), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["patient_id"], ["patient.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_symptomrecord_patient_id", "symptomrecord", ["patient_id"], unique=False)
    op.create_index("ix_symptomrecord_created_at", "symptomrecord", ["created_at"], unique=False)

    op.create_table(
        "prescription",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("patient_id", sa.Integer(), nullable=False),
        sa.Column("symptom_record_id", sa.Integer(), nullable=False),
        sa.Column("predicted_disease", sa.String(length=120), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("severity", sa.String(length=40), nullable=False),
        sa.Column("medicines_json", sa.Text(), nullable=False),
        sa.Column("precautions", sa.Text(), nullable=False),
        sa.Column("pdf_path", sa.String(length=300), nullable=True),
        sa.Column("status", sa.String(length=40), nullable=False, server_default="pending_review"),
        sa.Column("reviewed_by", sa.String(length=120), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["patient_id"], ["patient.id"]),
        sa.ForeignKeyConstraint(["symptom_record_id"], ["symptomrecord.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_prescription_patient_id", "prescription", ["patient_id"], unique=False)
    op.create_index("ix_prescription_symptom_record_id", "prescription", ["symptom_record_id"], unique=False)
    op.create_index("ix_prescription_predicted_disease", "prescription", ["predicted_disease"], unique=False)
    op.create_index("ix_prescription_status", "prescription", ["status"], unique=False)
    op.create_index("ix_prescription_created_at", "prescription", ["created_at"], unique=False)

    op.create_table(
        "auditevent",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("actor_username", sa.String(length=120), nullable=False),
        sa.Column("actor_role", sa.String(length=40), nullable=False),
        sa.Column("action", sa.String(length=80), nullable=False),
        sa.Column("resource_type", sa.String(length=60), nullable=False),
        sa.Column("resource_id", sa.String(length=60), nullable=True),
        sa.Column("outcome", sa.String(length=30), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_auditevent_actor_username", "auditevent", ["actor_username"], unique=False)
    op.create_index("ix_auditevent_action", "auditevent", ["action"], unique=False)
    op.create_index("ix_auditevent_created_at", "auditevent", ["created_at"], unique=False)

    op.create_table(
        "aimodelversion",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("version", sa.String(length=60), nullable=False),
        sa.Column("framework", sa.String(length=60), nullable=False),
        sa.Column("artifact_path", sa.String(length=300), nullable=True),
        sa.Column("status", sa.String(length=30), nullable=False, server_default="registered"),
        sa.Column("metrics_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name", "version", name="uq_model_name_version"),
    )
    op.create_index("ix_aimodelversion_status", "aimodelversion", ["status"], unique=False)

    op.create_table(
        "aiinferencerecord",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("prescription_id", sa.Integer(), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=True),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("predicted_disease", sa.String(length=120), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("severity", sa.String(length=40), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["model_version_id"], ["aimodelversion.id"]),
        sa.ForeignKeyConstraint(["prescription_id"], ["prescription.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_aiinferencerecord_prescription_id", "aiinferencerecord", ["prescription_id"], unique=False)
    op.create_index("ix_aiinferencerecord_created_at", "aiinferencerecord", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_aiinferencerecord_created_at", table_name="aiinferencerecord")
    op.drop_index("ix_aiinferencerecord_prescription_id", table_name="aiinferencerecord")
    op.drop_table("aiinferencerecord")

    op.drop_index("ix_aimodelversion_status", table_name="aimodelversion")
    op.drop_table("aimodelversion")

    op.drop_index("ix_auditevent_created_at", table_name="auditevent")
    op.drop_index("ix_auditevent_action", table_name="auditevent")
    op.drop_index("ix_auditevent_actor_username", table_name="auditevent")
    op.drop_table("auditevent")

    op.drop_index("ix_prescription_created_at", table_name="prescription")
    op.drop_index("ix_prescription_status", table_name="prescription")
    op.drop_index("ix_prescription_predicted_disease", table_name="prescription")
    op.drop_index("ix_prescription_symptom_record_id", table_name="prescription")
    op.drop_index("ix_prescription_patient_id", table_name="prescription")
    op.drop_table("prescription")

    op.drop_index("ix_symptomrecord_created_at", table_name="symptomrecord")
    op.drop_index("ix_symptomrecord_patient_id", table_name="symptomrecord")
    op.drop_table("symptomrecord")

    op.drop_index("ix_adminuser_role", table_name="adminuser")
    op.drop_index("ix_adminuser_username", table_name="adminuser")
    op.drop_table("adminuser")

    op.drop_index("ix_medicine_disease", table_name="medicine")
    op.drop_table("medicine")

    op.drop_index("ix_patient_created_at", table_name="patient")
    op.drop_index("ix_patient_status", table_name="patient")
    op.drop_index("ix_patient_phone", table_name="patient")
    op.drop_index("ix_patient_name", table_name="patient")
    op.drop_table("patient")
