from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import yaml

from mlops_project.gate import PROJECT_ROOT, evaluate_acceptance


class GateRefusedSmokeModel:
    classes_ = ["No", "Yes"]

    def predict(self, features):
        return [
            "Yes" if int(tenure) <= 4 else "No"
            for tenure in features["tenure"]
        ]

    def predict_proba(self, features):
        return [
            [0.2, 0.8] if int(tenure) <= 4 else [0.9, 0.1]
            for tenure in features["tenure"]
        ]


def _no_go_report() -> dict[str, object]:
    with (PROJECT_ROOT / "params.yaml").open(encoding="utf-8") as params_file:
        acceptance = yaml.safe_load(params_file)["acceptance"]
    slice_rows = [
        {
            "slice": rule["slice"],
            "group": "test",
            "n": rule["minimum_support"],
            "metrics": {rule["metric"]: 0.0},
        }
        for rule in acceptance["slice_rules"]
    ]
    return evaluate_acceptance(
        metrics={"model": {"accuracy": 0.0, "f1": 0.0}},
        slices={"slices": slice_rows},
        baseline=None,
        acceptance=acceptance,
    )


def test_smoke_cli_fails_identity_for_gate_rejected_model(tmp_path: Path):
    gate_report = _no_go_report()
    assert gate_report["verdict"] == "NO-GO"

    version_dir = tmp_path / "rejected"
    version_dir.mkdir()
    with (version_dir / "model.pkl").open("wb") as model_file:
        pickle.dump(GateRefusedSmokeModel(), model_file)
    (version_dir / "provenance.json").write_text(
        json.dumps(
            {
                "store_version": "rejected",
                "run_id": "gate-rejected-run",
                "gate_verdict": gate_report["verdict"],
            }
        ),
        encoding="utf-8",
    )

    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_project.smoke",
            "--version",
            "rejected",
            "--store-root",
            str(tmp_path),
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode == 1
    assert "identity: FAIL" in result.stdout
    assert "gate='NO-GO'" in result.stdout
    assert "contract: PASS" in result.stdout
    assert "behavior:head-no: PASS" in result.stdout
    assert "behavior:tail-yes: PASS" in result.stdout
    assert "Smoke test FAILED: 1/4 checks failed." in result.stdout
