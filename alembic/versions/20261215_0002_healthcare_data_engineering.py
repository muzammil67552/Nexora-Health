"""Phase 3 healthcare data engineering tables

Revision ID: 20261215_0002
Revises: 20261215_0001
Create Date: 2026-12-15

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261215_0002"
down_revision: Union[str, None] = "20261215_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "datasetsource",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("dataset_code", sa.String(length=80), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("source_organization", sa.String(length=200), nullable=False),
        sa.Column("source_url", sa.String(length=500), nullable=True),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("domain", sa.String(length=80), nullable=False),
        sa.Column("source_category", sa.String(length=60), nullable=False),
        sa.Column("collection_date", sa.String(length=40), nullable=True),
        sa.Column("publication_date", sa.String(length=40), nullable=True),
        sa.Column("license_name", sa.String(length=120), nullable=False),
        sa.Column("usage_permissions", sa.Text(), nullable=False),
        sa.Column("commercial_allowed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("commercial_restrictions", sa.Text(), nullable=True),
        sa.Column("redistribution_restrictions", sa.Text(), nullable=True),
        sa.Column("attribution_requirements", sa.Text(), nullable=True),
        sa.Column("original_format", sa.String(length=30), nullable=False),
        sa.Column("source_version", sa.String(length=60), nullable=False),
        sa.Column("verification_status", sa.String(length=30), nullable=False, server_default="pending"),
        sa.Column("approval_status", sa.String(length=30), nullable=False, server_default="pending"),
        sa.Column("owner_username", sa.String(length=120), nullable=False),
        sa.Column("imported_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("dataset_code"),
    )
    op.create_index("ix_datasetsource_dataset_code", "datasetsource", ["dataset_code"], unique=True)
    op.create_index("ix_datasetsource_domain", "datasetsource", ["domain"], unique=False)
    op.create_index("ix_datasetsource_source_category", "datasetsource", ["source_category"], unique=False)
    op.create_index("ix_datasetsource_verification_status", "datasetsource", ["verification_status"], unique=False)
    op.create_index("ix_datasetsource_approval_status", "datasetsource", ["approval_status"], unique=False)
    op.create_index("ix_datasetsource_imported_at", "datasetsource", ["imported_at"], unique=False)

    op.create_table(
        "datasetversion",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("dataset_name", sa.String(length=120), nullable=False),
        sa.Column("version", sa.String(length=60), nullable=False),
        sa.Column("source_version", sa.String(length=60), nullable=False),
        sa.Column("task_type", sa.String(length=60), nullable=False),
        sa.Column("total_records", sa.Integer(), nullable=False),
        sa.Column("accepted_records", sa.Integer(), nullable=False),
        sa.Column("rejected_records", sa.Integer(), nullable=False),
        sa.Column("missing_value_rate", sa.Float(), nullable=False),
        sa.Column("duplicate_rate", sa.Float(), nullable=False),
        sa.Column("processing_config_version", sa.String(length=40), nullable=False),
        sa.Column("cleaning_pipeline_version", sa.String(length=40), nullable=False),
        sa.Column("annotation_status", sa.String(length=40), nullable=False),
        sa.Column("review_status", sa.String(length=40), nullable=False),
        sa.Column("approval_status", sa.String(length=30), nullable=False),
        sa.Column("checksum_sha256", sa.String(length=64), nullable=False),
        sa.Column("artifact_path", sa.String(length=400), nullable=True),
        sa.Column("report_path", sa.String(length=400), nullable=True),
        sa.Column("split_methodology", sa.String(length=80), nullable=True),
        sa.Column("split_seed", sa.Integer(), nullable=True),
        sa.Column("created_by", sa.String(length=120), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], ["datasetsource.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("dataset_name", "version", name="uq_dataset_name_version"),
    )
    op.create_index("ix_datasetversion_source_id", "datasetversion", ["source_id"], unique=False)
    op.create_index("ix_datasetversion_dataset_name", "datasetversion", ["dataset_name"], unique=False)
    op.create_index("ix_datasetversion_task_type", "datasetversion", ["task_type"], unique=False)
    op.create_index("ix_datasetversion_approval_status", "datasetversion", ["approval_status"], unique=False)
    op.create_index("ix_datasetversion_created_at", "datasetversion", ["created_at"], unique=False)

    op.create_table(
        "datasetrecord",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("dataset_version_id", sa.Integer(), nullable=True),
        sa.Column("external_record_ref", sa.String(length=120), nullable=False),
        sa.Column("subject_group_key", sa.String(length=120), nullable=False),
        sa.Column("task_type", sa.String(length=60), nullable=False),
        sa.Column("label_origin", sa.String(length=50), nullable=False),
        sa.Column("title_or_concept", sa.String(length=200), nullable=False),
        sa.Column("normalized_concept", sa.String(length=200), nullable=False),
        sa.Column("symptoms_text", sa.Text(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("question_text", sa.Text(), nullable=True),
        sa.Column("answer_text", sa.Text(), nullable=True),
        sa.Column("duration", sa.String(length=120), nullable=True),
        sa.Column("severity", sa.String(length=40), nullable=True),
        sa.Column("onset", sa.String(length=80), nullable=True),
        sa.Column("associated_symptoms", sa.Text(), nullable=True),
        sa.Column("risk_factors", sa.Text(), nullable=True),
        sa.Column("red_flags", sa.Text(), nullable=True),
        sa.Column("clinical_context", sa.Text(), nullable=True),
        sa.Column("terminology_system", sa.String(length=40), nullable=True),
        sa.Column("terminology_code", sa.String(length=60), nullable=True),
        sa.Column("terminology_version", sa.String(length=40), nullable=True),
        sa.Column("terminology_source", sa.String(length=120), nullable=True),
        sa.Column("split_partition", sa.String(length=20), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("annotation_status", sa.String(length=40), nullable=False),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["datasetversion.id"]),
        sa.ForeignKeyConstraint(["source_id"], ["datasetsource.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_datasetrecord_source_id", "datasetrecord", ["source_id"], unique=False)
    op.create_index("ix_datasetrecord_dataset_version_id", "datasetrecord", ["dataset_version_id"], unique=False)
    op.create_index("ix_datasetrecord_subject_group_key", "datasetrecord", ["subject_group_key"], unique=False)
    op.create_index("ix_datasetrecord_task_type", "datasetrecord", ["task_type"], unique=False)
    op.create_index("ix_datasetrecord_label_origin", "datasetrecord", ["label_origin"], unique=False)
    op.create_index("ix_datasetrecord_normalized_concept", "datasetrecord", ["normalized_concept"], unique=False)
    op.create_index("ix_datasetrecord_split_partition", "datasetrecord", ["split_partition"], unique=False)
    op.create_index("ix_datasetrecord_content_hash", "datasetrecord", ["content_hash"], unique=False)
    op.create_index("ix_datasetrecord_annotation_status", "datasetrecord", ["annotation_status"], unique=False)

    op.create_table(
        "datasetquarantinerecord",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source_id", sa.Integer(), nullable=False),
        sa.Column("dataset_version_id", sa.Integer(), nullable=True),
        sa.Column("raw_row_number", sa.Integer(), nullable=False),
        sa.Column("reason_code", sa.String(length=60), nullable=False),
        sa.Column("reason_detail", sa.String(length=500), nullable=False),
        sa.Column("redacted_payload_json", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["datasetversion.id"]),
        sa.ForeignKeyConstraint(["source_id"], ["datasetsource.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_datasetquarantinerecord_source_id", "datasetquarantinerecord", ["source_id"], unique=False)
    op.create_index("ix_datasetquarantinerecord_dataset_version_id", "datasetquarantinerecord", ["dataset_version_id"], unique=False)
    op.create_index("ix_datasetquarantinerecord_reason_code", "datasetquarantinerecord", ["reason_code"], unique=False)

    op.create_table(
        "annotationreview",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("record_id", sa.Integer(), nullable=False),
        sa.Column("annotator_id", sa.String(length=120), nullable=False),
        sa.Column("reviewer_id", sa.String(length=120), nullable=True),
        sa.Column("label_assigned", sa.String(length=200), nullable=False),
        sa.Column("label_source", sa.String(length=80), nullable=False),
        sa.Column("evidence_reference", sa.String(length=500), nullable=True),
        sa.Column("confidence_notes", sa.Text(), nullable=True),
        sa.Column("disagreement_status", sa.String(length=30), nullable=False),
        sa.Column("review_decision", sa.String(length=30), nullable=False),
        sa.Column("revision_number", sa.Integer(), nullable=False),
        sa.Column("annotated_at", sa.DateTime(), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["record_id"], ["datasetrecord.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_annotationreview_record_id", "annotationreview", ["record_id"], unique=False)
    op.create_index("ix_annotationreview_disagreement_status", "annotationreview", ["disagreement_status"], unique=False)
    op.create_index("ix_annotationreview_review_decision", "annotationreview", ["review_decision"], unique=False)


def downgrade() -> None:
    op.drop_table("annotationreview")
    op.drop_table("datasetquarantinerecord")
    op.drop_table("datasetrecord")
    op.drop_table("datasetversion")
    op.drop_table("datasetsource")
