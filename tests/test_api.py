from __future__ import annotations

import json
import pickle
from pathlib import Path

from fastapi.testclient import TestClient

from mlops_project.api import PredictionRequest, create_app
from mlops_project.schemas import ModelInputSchema


class FixedModel:
    classes_ = ["No", "Yes"]

    def predict(self, features):
        return ["Yes"] * len(features)

    def predict_proba(self, features):
        return [[0.25, 0.75]] * len(features)


def _valid_payload() -> dict[str, object]:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 10,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 299.0,
    }


def _write_serving_artifacts(tmp_path: Path) -> tuple[Path, Path, Path]:
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as model_file:
        pickle.dump(FixedModel(), model_file)

    run_id_path = tmp_path / "run_id.txt"
    run_id_path.write_text("test-run-123", encoding="utf-8")
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps({"run_id": "test-run-123", "verdict": "GO"}),
        encoding="utf-8",
    )
    return model_path, run_id_path, gate_path


def test_request_fields_match_model_input_contract():
    assert list(PredictionRequest.model_fields) == list(
        ModelInputSchema.to_schema().columns
    )


def test_health_returns_loaded_model_identity(tmp_path: Path):
    model_path, run_id_path, gate_path = _write_serving_artifacts(tmp_path)
    app = create_app(
        model_path=model_path,
        run_id_path=run_id_path,
        gate_path=gate_path,
        model_version="test-v1",
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "test-v1",
        "run_id": "test-run-123",
        "gate_verdict": "GO",
    }


def test_health_uses_version_provenance_next_to_stored_model(tmp_path: Path):
    model_path, _, _ = _write_serving_artifacts(tmp_path)
    (tmp_path / "provenance.json").write_text(
        json.dumps(
            {
                "store_version": "v2",
                "run_id": "store-run-456",
                "gate_verdict": "GO",
            }
        ),
        encoding="utf-8",
    )
    app = create_app(model_path=model_path)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_version"] == "v2"
    assert response.json()["run_id"] == "store-run-456"


def test_health_is_unavailable_without_a_model(tmp_path: Path):
    app = create_app(
        model_path=tmp_path / "missing-model.pkl",
        run_id_path=tmp_path / "missing-run-id.txt",
        gate_path=tmp_path / "missing-gate.json",
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert "model not loaded" in response.json()["detail"]


def test_health_is_unavailable_when_gate_run_does_not_match_model(tmp_path: Path):
    model_path, run_id_path, gate_path = _write_serving_artifacts(tmp_path)
    gate_path.write_text(
        json.dumps({"run_id": "different-run", "verdict": "GO"}),
        encoding="utf-8",
    )
    app = create_app(
        model_path=model_path,
        run_id_path=run_id_path,
        gate_path=gate_path,
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert "does not match" in response.json()["detail"]


def test_predict_returns_prediction_for_valid_record(tmp_path: Path):
    model_path, run_id_path, gate_path = _write_serving_artifacts(tmp_path)
    app = create_app(
        model_path=model_path,
        run_id_path=run_id_path,
        gate_path=gate_path,
        model_version="test-v1",
    )

    with TestClient(app) as client:
        response = client.post("/predict", json=_valid_payload())

    assert response.status_code == 200
    assert response.json() == {
        "prediction": "Yes",
        "probability": 0.75,
        "model_version": "test-v1",
    }


def test_predict_names_failed_model_input_check(tmp_path: Path):
    model_path, run_id_path, gate_path = _write_serving_artifacts(tmp_path)
    app = create_app(
        model_path=model_path,
        run_id_path=run_id_path,
        gate_path=gate_path,
    )
    payload = _valid_payload()
    payload["MonthlyCharges"] = 501.0

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
    failure = response.json()["detail"]["failures"][0]
    assert failure["field"] == "MonthlyCharges"
    assert failure["check"] == "less_than_or_equal_to(500.0)"
