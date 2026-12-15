"""Phase 4 AI training experiments, evaluation reports, and model registry extensions

Revision ID: 20261215_0003
Revises: 20261215_0002
Create Date: 2026-12-15

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261215_0003"
down_revision: Union[str, None] = "20261215_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "trainingexperiment",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("experiment_code", sa.String(length=80), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("task_type", sa.String(length=60), nullable=False),
        sa.Column("model_family", sa.String(length=80), nullable=False),
        sa.Column("model_architecture", sa.String(length=120), nullable=False),
        sa.Column("dataset_version_id", sa.Integer(), nullable=False),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("device_target", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("metrics_json", sa.Text(), nullable=True),
        sa.Column("artifact_path", sa.String(length=400), nullable=True),
        sa.Column("checkpoint_dir", sa.String(length=400), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("created_by", sa.String(length=120), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["datasetversion.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("experiment_code"),
    )
    op.create_index("ix_trainingexperiment_experiment_code", "trainingexperiment", ["experiment_code"], unique=True)
    op.create_index("ix_trainingexperiment_task_type", "trainingexperiment", ["task_type"], unique=False)
    op.create_index("ix_trainingexperiment_dataset_version_id", "trainingexperiment", ["dataset_version_id"], unique=False)
    op.create_index("ix_trainingexperiment_status", "trainingexperiment", ["status"], unique=False)
    op.create_index("ix_trainingexperiment_created_at", "trainingexperiment", ["created_at"], unique=False)

    with op.batch_alter_table("aimodelversion") as batch_op:
        batch_op.add_column(sa.Column("model_family", sa.String(length=80), nullable=False, server_default="traditional_ml"))
        batch_op.add_column(sa.Column("architecture", sa.String(length=120), nullable=False, server_default="tfidf_voting"))
        batch_op.add_column(sa.Column("task_type", sa.String(length=60), nullable=False, server_default="clinical_classification"))
        batch_op.add_column(sa.Column("artifact_checksum", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("experiment_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("dataset_version_id", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("evaluation_report_path", sa.String(length=400), nullable=True))
        batch_op.add_column(sa.Column("approval_status", sa.String(length=30), nullable=False, server_default="draft"))
        batch_op.add_column(sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch_op.add_column(sa.Column("approved_by", sa.String(length=120), nullable=True))
        batch_op.add_column(sa.Column("approved_at", sa.DateTime(), nullable=True))
        batch_op.create_foreign_key("fk_aimodelversion_experiment", "trainingexperiment", ["experiment_id"], ["id"])
        batch_op.create_foreign_key("fk_aimodelversion_datasetversion", "datasetversion", ["dataset_version_id"], ["id"])
        batch_op.create_index("ix_aimodelversion_task_type", ["task_type"], unique=False)
        batch_op.create_index("ix_aimodelversion_approval_status", ["approval_status"], unique=False)
        batch_op.create_index("ix_aimodelversion_is_active", ["is_active"], unique=False)

    with op.batch_alter_table("aiinferencerecord") as batch_op:
        batch_op.add_column(sa.Column("is_fallback", sa.Boolean(), nullable=False, server_default=sa.false()))
        batch_op.add_column(sa.Column("inference_status", sa.String(length=30), nullable=False, server_default="success"))

    op.create_table(
        "evaluationreport",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("experiment_id", sa.Integer(), nullable=True),
        sa.Column("dataset_version_id", sa.Integer(), nullable=False),
        sa.Column("split_partition", sa.String(length=20), nullable=False),
        sa.Column("accuracy", sa.Float(), nullable=False),
        sa.Column("macro_f1", sa.Float(), nullable=False),
        sa.Column("weighted_f1", sa.Float(), nullable=False),
        sa.Column("brier_score", sa.Float(), nullable=True),
        sa.Column("red_flag_recall", sa.Float(), nullable=True),
        sa.Column("metrics_json", sa.Text(), nullable=False),
        sa.Column("clinician_reviewed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("reviewer_id", sa.String(length=120), nullable=True),
        sa.Column("review_notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["datasetversion.id"]),
        sa.ForeignKeyConstraint(["experiment_id"], ["trainingexperiment.id"]),
        sa.ForeignKeyConstraint(["model_version_id"], ["aimodelversion.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_evaluationreport_model_version_id", "evaluationreport", ["model_version_id"], unique=False)
    op.create_index("ix_evaluationreport_dataset_version_id", "evaluationreport", ["dataset_version_id"], unique=False)
    op.create_index("ix_evaluationreport_clinician_reviewed", "evaluationreport", ["clinician_reviewed"], unique=False)
    op.create_index("ix_evaluationreport_created_at", "evaluationreport", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_table("evaluationreport")
    with op.batch_alter_table("aiinferencerecord") as batch_op:
        batch_op.drop_column("inference_status")
        batch_op.drop_column("is_fallback")
    with op.batch_alter_table("aimodelversion") as batch_op:
        batch_op.drop_index("ix_aimodelversion_is_active")
        batch_op.drop_index("ix_aimodelversion_approval_status")
        batch_op.drop_index("ix_aimodelversion_task_type")
        batch_op.drop_constraint("fk_aimodelversion_datasetversion", type_="foreignkey")
        batch_op.drop_constraint("fk_aimodelversion_experiment", type_="foreignkey")
        batch_op.drop_column("approved_at")
        batch_op.drop_column("approved_by")
        batch_op.drop_column("is_active")
        batch_op.drop_column("approval_status")
        batch_op.drop_column("evaluation_report_path")
        batch_op.drop_column("dataset_version_id")
        batch_op.drop_column("experiment_id")
        batch_op.drop_column("artifact_checksum")
        batch_op.drop_column("task_type")
        batch_op.drop_column("architecture")
        batch_op.drop_column("model_family")
    op.drop_table("trainingexperiment")
