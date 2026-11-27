from __future__ import annotations

import json

import pytest
import yaml

from mlops_project import gate


def _acceptance():
    return {
        "criteria_version": "1",
        "absolute_floors": {"accuracy": 0.79, "f1": 0.78},
        "regression": {"primary_metric": "f1", "tolerance": 0.01},
        "slice_rules": [
            {
                "slice": "senior_citizen",
                "metric": "f1",
                "minimum": 0.65,
                "minimum_support": 200,
            }
        ],
    }


def _metrics():
    return {"model": {"accuracy": 0.802, "f1": 0.7939}}


def _slices():
    return {
        "slices": [
            {
                "slice": "senior_citizen",
                "group": "non_senior",
                "n": 1187,
                "metrics": {"f1": 0.8125},
            },
            {
                "slice": "senior_citizen",
                "group": "senior",
                "n": 222,
                "metrics": {"f1": 0.692},
            },
        ]
    }


def test_acceptance_passes_with_baseline_and_supported_slices():
    baseline = {"metrics": {"f1": 0.7939}}

    result = gate.evaluate_acceptance(_metrics(), _slices(), baseline, _acceptance())

    assert result["verdict"] == "GO"
    assert all(check["status"] == "pass" for check in result["checks"])


def test_acceptance_fails_when_floor_or_slice_support_is_not_met():
    metrics = {"model": {"accuracy": 0.75, "f1": 0.70}}
    slices = {
        "slices": [
            {
                "slice": "senior_citizen",
                "group": "senior",
                "n": 50,
                "metrics": {"f1": 0.8},
            }
        ]
    }
    baseline = {"metrics": {"f1": 0.79}}

    result = gate.evaluate_acceptance(metrics, slices, baseline, _acceptance())

    assert result["verdict"] == "NO-GO"
    assert any(
        check["name"] == "slice.senior_citizen.senior.f1"
        and check["status"] == "fail"
        for check in result["checks"]
    )


def test_missing_baseline_skips_regression_without_passing_verdict():
    result = gate.evaluate_acceptance(_metrics(), _slices(), None, _acceptance())

    assert result["verdict"] == "SKIPPED"
    assert any(
        check["name"] == "regression.f1" and check["status"] == "skipped"
        for check in result["checks"]
    )


def test_run_gate_writes_no_go_and_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "PROJECT_ROOT", tmp_path)
    reports = tmp_path / "reports"
    metrics_dir = tmp_path / "metrics"
    models_dir = tmp_path / "models"
    reports.mkdir()
    metrics_dir.mkdir()
    models_dir.mkdir()
    (tmp_path / "params.yaml").write_text(
        yaml.safe_dump({"acceptance": _acceptance()}),
        encoding="utf-8",
    )
    (metrics_dir / "metrics.json").write_text(
        json.dumps({"model": {"accuracy": 0.5, "f1": 0.4}}),
        encoding="utf-8",
    )
    (metrics_dir / "slices.json").write_text(
        json.dumps(_slices()),
        encoding="utf-8",
    )
    (models_dir / "run_id.txt").write_text("candidate-run", encoding="utf-8")

    with pytest.raises(RuntimeError, match="NO-GO"):
        gate.run_gate()

    report = json.loads((reports / "gate.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "NO-GO"
    assert report["run_id"] == "candidate-run"
