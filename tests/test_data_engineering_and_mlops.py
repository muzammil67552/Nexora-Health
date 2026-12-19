import pytest

from app.ai_platform.evaluation import evaluate_classification_predictions


def test_data_engineering_and_stage1_mlops_pipeline(admin_client, test_env):
    # 1. Write synthetic sample CSV into protected raw storage
    raw_file = test_env.datasets_storage_dir / "raw" / "pytest_sample.csv"
    raw_file.write_text(
        "\n".join(
            [
                "title_or_concept,symptoms_text,subject_group_key,label_origin,email",
                "flu,fever and body ache for 2 days,grp_1,clinician_reviewed,",
                "Common Cold,runny nose and sneezing,grp_2,clinician_reviewed,",
                "Migraine,headache with light sensitivity,grp_3,clinician_reviewed,",
                "Gastritis,stomach burning and nausea,grp_4,clinician_reviewed,",
                "Influenza,chills and fatigue,grp_5,clinician_reviewed,",
                "Common Cold,sore throat and congestion,grp_6,clinician_reviewed,",
                "Common Cold,runny nose and sneezing,grp_7,clinician_reviewed,",
                "bad_pii,fever,grp_8,clinician_reviewed,leak@example.com",
            ]
        ),
        encoding="utf-8",
    )

    # 2. Register source
    src_resp = admin_client.post(
        "/api/data/sources",
        json={
            "dataset_code": "pytest_opd_src",
            "name": "Pytest Synthetic OPD",
            "source_organization": "Nexora QA",
            "description": "Synthetic test dataset for pipeline verification",
            "domain": "opd",
            "source_category": "expert_reviewed",
            "license_name": "Internal-Test",
            "usage_permissions": "Internal automated testing only",
            "commercial_allowed": False,
            "original_format": "csv",
            "source_version": "1.0.0",
        },
    )
    assert src_resp.status_code == 201
    source_id = src_resp.json()["id"]

    # 3. Unapproved source cannot be ingested
    unapproved_ingest = admin_client.post(
        "/api/data/ingest",
        json={
            "source_id": source_id,
            "dataset_name": "pytest_opd",
            "version": "1.0.0",
            "task_type": "symptom_understanding",
            "raw_filename": "pytest_sample.csv",
        },
    )
    assert unapproved_ingest.status_code == 400

    # 4. Approve source & ingest
    assert (
        admin_client.post(
            f"/api/data/sources/{source_id}/approve",
            json={"verification_status": "verified", "approval_status": "approved"},
        ).status_code
        == 200
    )
    ingest_resp = admin_client.post(
        "/api/data/ingest",
        json={
            "source_id": source_id,
            "dataset_name": "pytest_opd",
            "version": "1.0.0",
            "task_type": "symptom_understanding",
            "raw_filename": "pytest_sample.csv",
        },
    )
    assert ingest_resp.status_code == 201
    version_id = ingest_resp.json()["id"]
    assert ingest_resp.json()["accepted_records"] == 6
    assert ingest_resp.json()["rejected_records"] == 2  # 1 duplicate + 1 PII

    # 5. Split & approve dataset version
    split_resp = admin_client.post(
        f"/api/data/versions/{version_id}/split",
        json={"train_ratio": 0.67, "val_ratio": 0.17, "test_ratio": 0.16, "random_seed": 42},
    )
    assert split_resp.status_code == 200
    assert admin_client.post(f"/api/data/versions/{version_id}/approve").status_code == 200

    # 6. CPU guardrail rejects decoder_llm_peft on cpu
    llm_resp = admin_client.post(
        "/api/mlops/experiments",
        json={
            "experiment_code": "exp_llm_cpu_block",
            "name": "Blocked LLM",
            "model_identifier": "test-llm",
            "model_family": "decoder_llm_peft",
            "model_architecture": "llama-7b",
            "dataset_version_id": version_id,
            "task_type": "clinical_qa",
            "device": "cpu",
        },
    )
    assert llm_resp.status_code == 422

    # 7. Approve records for training and run Stage 1 baseline
    from sqlmodel import select
    from app.database.connection import engine
    from app.models.entities import DatasetRecord
    from sqlmodel import Session

    with Session(engine) as session:
        recs = session.exec(
            select(DatasetRecord).where(DatasetRecord.dataset_version_id == version_id)
        ).all()
        for r in recs:
            r.annotation_status = "approved"
            session.add(r)
        session.commit()

    exp_resp = admin_client.post(
        "/api/mlops/experiments",
        json={
            "experiment_code": "exp_pytest_baseline",
            "name": "Pytest Stage 1 Baseline",
            "model_identifier": "nexora-baseline",
            "model_family": "traditional_ml",
            "model_architecture": "tfidf_voting",
            "dataset_version_id": version_id,
            "task_type": "clinical_classification",
            "device": "cpu",
        },
    )
    assert exp_resp.status_code == 201
    exp_id = exp_resp.json()["id"]

    run_resp = admin_client.post(f"/api/mlops/experiments/{exp_id}/run-baseline")
    assert run_resp.status_code == 200
    model_id = run_resp.json()["model_version_id"]
    report_id = run_resp.json()["evaluation_report_id"]

    # Cannot approve model before clinician review
    assert admin_client.post(f"/api/mlops/models/{model_id}/approve").status_code == 400

    # Review evaluation -> approve -> activate
    assert (
        admin_client.post(
            f"/api/mlops/evaluations/{report_id}/review",
            json={"clinician_reviewed": True, "review_notes": "Approved in pytest"},
        ).status_code
        == 200
    )
    assert admin_client.post(f"/api/mlops/models/{model_id}/approve").status_code == 200
    act_resp = admin_client.post(f"/api/mlops/models/{model_id}/activate")
    assert act_resp.status_code == 200
    assert act_resp.json()["is_active"] is True


def test_evaluation_rejects_train_split():
    with pytest.raises(ValueError):
        evaluate_classification_predictions(
            y_true=["Influenza"],
            y_pred=["Influenza"],
            split_partition="train",
        )
