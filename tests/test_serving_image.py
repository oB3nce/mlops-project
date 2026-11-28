from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlops_project.serving_image import verify_serving_image_inputs


def _write_image_inputs(
    project_root: Path,
    *,
    run_id: str = "candidate-run",
    gate_run_id: str = "candidate-run",
    verdict: str = "GO",
) -> None:
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(parents=True)
    reports_dir.mkdir()
    (models_dir / "model.pkl").write_bytes(b"test model")
    (models_dir / "run_id.txt").write_text(run_id, encoding="utf-8")
    (reports_dir / "gate.json").write_text(
        json.dumps({"run_id": gate_run_id, "verdict": verdict}),
        encoding="utf-8",
    )


def test_image_inputs_require_go_for_the_model_run(tmp_path: Path):
    _write_image_inputs(tmp_path)

    assert verify_serving_image_inputs(tmp_path) == "candidate-run"


def test_image_inputs_reject_no_go_verdict(tmp_path: Path):
    _write_image_inputs(tmp_path, verdict="NO-GO")

    with pytest.raises(RuntimeError, match="gate verdict is 'NO-GO'"):
        verify_serving_image_inputs(tmp_path)


def test_image_inputs_reject_stale_go_verdict(tmp_path: Path):
    _write_image_inputs(tmp_path, gate_run_id="previous-run")

    with pytest.raises(RuntimeError, match="does not match candidate run ID"):
        verify_serving_image_inputs(tmp_path)
