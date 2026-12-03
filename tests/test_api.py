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


def test_unknown_paths_share_one_request_counter_series(tmp_path: Path):
    app = create_app(
        model_path=tmp_path / "missing-model.pkl",
        run_id_path=tmp_path / "missing-run-id.txt",
        gate_path=tmp_path / "missing-gate.json",
    )

    with TestClient(app) as client:
        assert client.get("/not-a-route/first").status_code == 404
        assert client.get("/another-unknown/path").status_code == 404
        response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_request_duration_seconds_bucket" in response.text
    assert 'le="0.005"' in response.text

    counter_samples = [
        line
        for line in response.text.splitlines()
        if line.startswith("http_requests_total{")
    ]
    assert len(counter_samples) == 1
    assert 'method="GET"' in counter_samples[0]
    assert 'route="unmatched"' in counter_samples[0]
    assert 'status_code="404"' in counter_samples[0]
    assert counter_samples[0].endswith(" 2.0")
    assert "/not-a-route/first" not in response.text
    assert "/another-unknown/path" not in response.text
    assert (
        'http_request_duration_seconds_count{method="GET",route="unmatched"} 2.0'
        in response.text
    )


def test_metrics_use_route_template_and_response_status(tmp_path: Path):
    app = create_app(
        model_path=tmp_path / "missing-model.pkl",
        run_id_path=tmp_path / "missing-run-id.txt",
        gate_path=tmp_path / "missing-gate.json",
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        response = client.get("/metrics")

    counter_samples = [
        line
        for line in response.text.splitlines()
        if line.startswith("http_requests_total{")
    ]
    assert len(counter_samples) == 1
    assert 'route="/health"' in counter_samples[0]
    assert 'status_code="503"' in counter_samples[0]
    assert counter_samples[0].endswith(" 1.0")


def test_request_and_prediction_logs_share_id_and_skip_invalid_requests(
    tmp_path: Path,
):
    model_path, run_id_path, gate_path = _write_serving_artifacts(tmp_path)
    request_log = tmp_path / "logs" / "requests.jsonl"
    prediction_log = tmp_path / "logs" / "predictions.jsonl"
    app = create_app(
        model_path=model_path,
        run_id_path=run_id_path,
        gate_path=gate_path,
        request_log_path=request_log,
        prediction_log_path=prediction_log,
    )
    invalid_payload = _valid_payload()
    invalid_payload["MonthlyCharges"] = 501.0

    with TestClient(app) as client:
        valid_response = client.post("/predict", json=_valid_payload())
        invalid_response = client.post("/predict", json=invalid_payload)

    valid_request_id = valid_response.headers["x-request-id"]
    invalid_request_id = invalid_response.headers["x-request-id"]
    assert valid_response.status_code == 200
    assert invalid_response.status_code == 422
    assert valid_request_id != invalid_request_id

    request_records = [
        json.loads(line) for line in request_log.read_text(encoding="utf-8").splitlines()
    ]
    prediction_records = [
        json.loads(line)
        for line in prediction_log.read_text(encoding="utf-8").splitlines()
    ]
    assert [
        (record["request_id"], record["route"], record["status_code"])
        for record in request_records
    ] == [
        (valid_request_id, "/predict", 200),
        (invalid_request_id, "/predict", 422),
    ]
    assert len(prediction_records) == 1
    assert prediction_records[0]["request_id"] == valid_request_id
    assert prediction_records[0]["inputs"]["MonthlyCharges"] == 29.85
    assert prediction_records[0]["prediction"] == "Yes"
