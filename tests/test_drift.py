from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest
import yaml
from prometheus_client import CollectorRegistry, generate_latest

from mlops_project.drift_metrics import DriftMetricsCollector
from mlops_project.drift_monitor import (
    POLICY_PATH,
    classify_drift,
    choose_action,
    compute_psi,
    load_policy,
    make_cohort,
)


def test_psi_is_zero_for_identical_windows_and_positive_after_shift():
    reference = pd.Series(np.linspace(0, 100, 1000))

    assert compute_psi(reference, reference) == pytest.approx(0.0)
    assert compute_psi(reference, reference + 30) > 0.1


def test_drift_policy_requires_a_minimum_window_and_threshold():
    policy = load_policy()

    assert classify_drift(1.0, 1000, 50, policy) == "INSUFFICIENT"
    assert classify_drift(0.02, 1000, 800, policy) == "NO_DRIFT"
    assert classify_drift(0.2, 1000, 800, policy) == "DRIFT"


@pytest.mark.parametrize(
    ("verdict", "degradation", "expected"),
    [
        ("DRIFT", True, "rollback"),
        ("DRIFT", False, "collect_labels"),
        ("NO_DRIFT", True, "investigate"),
        ("NO_DRIFT", False, "no_action"),
        ("INSUFFICIENT", False, "collect_more_data"),
    ],
)
def test_reaction_policy_maps_verdict_to_action(verdict, degradation, expected):
    assert choose_action(verdict, degradation, load_policy()) == expected


def test_policy_rejects_paging_on_input_drift_alone(tmp_path):
    policy_path = tmp_path / "drift.yaml"
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    policy["actions"]["drift_only"] = "page"
    policy_path.write_text(yaml.safe_dump(policy), encoding="utf-8")

    with pytest.raises(ValueError, match="must not page"):
        load_policy(policy_path)


def test_synthetic_drift_cohort_preserves_labels_and_shifts_charges():
    policy = load_policy()
    heldout = pd.DataFrame(
        {
            "MonthlyCharges": np.linspace(1, 100, 100),
        }
    )
    labels = pd.Series(["No", "Yes"] * 50)
    reference = heldout.copy()

    cohort = make_cohort(
        heldout,
        labels,
        reference,
        cohort="drifted",
        count=100,
        seed=3,
        policy=policy,
    )

    assert len(cohort) == 100
    assert set(cohort["__actual__"]) == {"No", "Yes"}
    assert cohort["MonthlyCharges"].median() > heldout["MonthlyCharges"].median()


def test_drift_collector_exports_report_values(tmp_path):
    report_path = tmp_path / "drift.json"
    report_path.write_text(
        json.dumps(
            {
                "generated_at_epoch": 1_700_000_000,
                "psi": 0.2,
                "threshold": 0.1,
                "reference_samples": 1000,
                "current_samples": 800,
                "min_samples": 300,
                "verdict": "DRIFT",
                "degradation": {"degradation": True},
            }
        ),
        encoding="utf-8",
    )
    registry = CollectorRegistry()
    registry.register(DriftMetricsCollector(report_path))

    metrics = generate_latest(registry).decode("utf-8")

    assert "mlops_drift_report_available 1.0" in metrics
    assert "mlops_drift_psi 0.2" in metrics
    assert "mlops_drift_detected 1.0" in metrics
    assert "mlops_model_degradation_detected 1.0" in metrics


def test_drift_collector_marks_missing_report_unavailable(tmp_path):
    registry = CollectorRegistry()
    registry.register(DriftMetricsCollector(tmp_path / "missing.json"))

    metrics = generate_latest(registry).decode("utf-8")

    assert "mlops_drift_report_available 0.0" in metrics
