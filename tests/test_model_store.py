from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from mlops_project.model_store import (
    check_release_plan,
    list_versions,
    publish_version,
)


def _write_candidate(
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
    (models_dir / "model.pkl").write_bytes(b"model artifact")
    (models_dir / "run_id.txt").write_text(run_id, encoding="utf-8")
    (reports_dir / "gate.json").write_text(
        json.dumps(
            {
                "run_id": gate_run_id,
                "verdict": verdict,
                "criteria_version": "1",
            }
        ),
        encoding="utf-8",
    )


def test_publish_copies_model_and_records_gate_provenance(tmp_path: Path):
    _write_candidate(tmp_path)

    provenance = publish_version("v1", project_root=tmp_path)
    published_path = tmp_path / "model-store" / "v1"

    assert (published_path / "model.pkl").read_bytes() == b"model artifact"
    assert json.loads((published_path / "provenance.json").read_text()) == provenance
    assert provenance == {
        "store_version": "v1",
        "run_id": "candidate-run",
        "gate_verdict": "GO",
        "criteria_version": "1",
        "gate_report": {
            "run_id": "candidate-run",
            "verdict": "GO",
            "criteria_version": "1",
        },
    }


def test_non_go_requires_force_and_force_records_real_verdict(tmp_path: Path):
    _write_candidate(tmp_path, verdict="NO-GO")

    with pytest.raises(RuntimeError, match="recorded gate verdict is 'NO-GO'"):
        publish_version("rejected", project_root=tmp_path)
    assert not (tmp_path / "model-store" / "rejected").exists()

    provenance = publish_version("rejected", project_root=tmp_path, force=True)

    assert provenance["gate_verdict"] == "NO-GO"
    assert json.loads(
        (tmp_path / "model-store" / "rejected" / "provenance.json").read_text()
    )["gate_verdict"] == "NO-GO"


def test_force_does_not_allow_a_stale_gate_run_id(tmp_path: Path):
    _write_candidate(tmp_path, gate_run_id="previous-run", verdict="NO-GO")

    with pytest.raises(RuntimeError, match="does not match model run ID"):
        publish_version("v1", project_root=tmp_path, force=True)


def test_publish_refuses_to_overwrite_a_version(tmp_path: Path):
    _write_candidate(tmp_path)
    publish_version("v1", project_root=tmp_path)

    with pytest.raises(FileExistsError, match="already exists"):
        publish_version("v1", project_root=tmp_path)


def test_release_check_requires_both_referenced_go_versions(tmp_path: Path):
    _write_candidate(tmp_path)
    publish_version("v1", project_root=tmp_path)
    publish_version("v2", project_root=tmp_path)
    (tmp_path / "release.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"candidate": "v2", "replaces": "v1"},
                "strategy": "canary",
                "canary": {"percent": 10},
                "smoke": {"min_probability_spread": 0.5},
                "load": {
                    "expected_rps": 10,
                    "max_p95_ms": 500,
                    "max_error_rate": 0.01,
                },
                "promote": {"when": ["smoke passes"]},
                "rollback": {"when": ["health fails"]},
            }
        ),
        encoding="utf-8",
    )

    plan = check_release_plan(tmp_path)

    assert plan["model"] == {"candidate": "v2", "replaces": "v1"}
    assert [row["version"] for row in list_versions(tmp_path)] == ["v1", "v2"]


def test_store_version_cannot_escape_store_directory(tmp_path: Path):
    _write_candidate(tmp_path)

    with pytest.raises(ValueError, match="Version must start"):
        publish_version("..\\outside", project_root=tmp_path)
