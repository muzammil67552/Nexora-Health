import hashlib
import json
import zipfile
from pathlib import Path

from app.ai_platform.cloud_gpu_worker import verify_bundle_integrity


def test_cloud_bundle_export_and_import_checksum_guard(admin_client, test_env):
    # 1. Prepare approved dataset
    raw_file = test_env.datasets_storage_dir / "raw" / "cloud_sample.csv"
    raw_file.write_text(
        "\n".join(
            [
                "title_or_concept,symptoms_text,subject_group_key,label_origin",
                "Influenza,high fever and chills,c_1,clinician_reviewed",
                "Common Cold,runny nose and sneezing,c_2,clinician_reviewed",
                "Migraine,throbbing headache and aura,c_3,clinician_reviewed",
                "Gastritis,burning stomach pain,c_4,clinician_reviewed",
            ]
        ),
        encoding="utf-8",
    )
    src_id = admin_client.post(
        "/api/data/sources",
        json={
            "dataset_code": "cloud_test_src",
            "name": "Cloud Test OPD",
            "source_organization": "Nexora QA",
            "description": "Synthetic dataset for cloud bundle tests",
            "domain": "opd",
            "source_category": "expert_reviewed",
            "license_name": "Internal-Test",
            "usage_permissions": "Internal testing",
            "commercial_allowed": False,
            "original_format": "csv",
            "source_version": "1.0.0",
        },
    ).json()["id"]
    admin_client.post(
        f"/api/data/sources/{src_id}/approve",
        json={"verification_status": "verified", "approval_status": "approved"},
    )
    ver_id = admin_client.post(
        "/api/data/ingest",
        json={
            "source_id": src_id,
            "dataset_name": "cloud_test_ds",
            "version": "1.0.0",
            "task_type": "symptom_understanding",
            "raw_filename": "cloud_sample.csv",
        },
    ).json()["id"]
    admin_client.post(
        f"/api/data/versions/{ver_id}/split",
        json={"train_ratio": 0.5, "val_ratio": 0.25, "test_ratio": 0.25, "random_seed": 42},
    )
    admin_client.post(
        f"/api/data/versions/{ver_id}/review-batch",
        json={
            "label_source": "clinician_reviewed",
            "evidence_reference": "Pytest cloud QA",
            "review_decision": "approved",
        },
    )
    admin_client.post(f"/api/data/versions/{ver_id}/approve")

    # 2. Create encoder_transformer experiment targeting cloud GPU (device='cuda')
    exp_resp = admin_client.post(
        "/api/mlops/experiments",
        json={
            "experiment_code": "exp_pubmedbert_test",
            "name": "PubMedBERT Cloud Test",
            "model_identifier": "nexora-pubmedbert",
            "model_family": "encoder_transformer",
            "model_architecture": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
            "dataset_version_id": ver_id,
            "task_type": "clinical_classification",
            "device": "cpu",
            "batch_size": 8,
        },
    )
    assert exp_resp.status_code == 201
    exp_id = exp_resp.json()["id"]

    # 3. Export bundle & verify manifest SHA-256
    exp_bundle = admin_client.post(f"/api/mlops/experiments/{exp_id}/export-bundle")
    assert exp_bundle.status_code == 200
    bundle_dir = Path(exp_bundle.json()["bundle_dir"])
    manifest = verify_bundle_integrity(bundle_dir)
    assert manifest["experiment_code"] == "exp_pubmedbert_test"

    # 4. Simulate cloud output zip + evaluation_report.json in protected artifacts dir
    artifacts_dir = test_env.ai_storage_dir / "artifacts"
    zip_path = artifacts_dir / "exp_pubmedbert_test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("label_map.json", json.dumps({"Influenza": 0, "Common Cold": 1}))

    zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    report_path = artifacts_dir / "exp_pubmedbert_test_eval.json"
    report_path.write_text(
        json.dumps(
            {
                "experiment_code": "exp_pubmedbert_test",
                "artifact_checksum_sha256": "0" * 64,  # intentionally wrong
                "evaluation": {"split_partition": "validation", "accuracy": 0.9, "macro_f1": 0.88, "weighted_f1": 0.89},
            }
        ),
        encoding="utf-8",
    )

    # Checksum mismatch must be rejected
    bad_import = admin_client.post(
        "/api/mlops/models/import-cloud-result",
        json={
            "experiment_code": "exp_pubmedbert_test",
            "model_name": "nexora-pubmedbert",
            "model_version": "1.0.0",
            "artifact_zip_filename": "exp_pubmedbert_test.zip",
            "evaluation_report_filename": "exp_pubmedbert_test_eval.json",
        },
    )
    assert bad_import.status_code == 400

    # Fix checksum -> import succeeds as candidate pending review
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    report_data["artifact_checksum_sha256"] = zip_sha
    report_path.write_text(json.dumps(report_data), encoding="utf-8")

    ok_import = admin_client.post(
        "/api/mlops/models/import-cloud-result",
        json={
            "experiment_code": "exp_pubmedbert_test",
            "model_name": "nexora-pubmedbert",
            "model_version": "1.0.0",
            "artifact_zip_filename": "exp_pubmedbert_test.zip",
            "evaluation_report_filename": "exp_pubmedbert_test_eval.json",
        },
    )
    assert ok_import.status_code == 201
    assert ok_import.json()["status"] == "candidate_pending_review"
