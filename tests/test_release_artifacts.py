from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mlops_project import release_artifacts


def _write_store_version(root: Path, version: str, run_id: str) -> None:
    directory = root / "model-store" / version
    directory.mkdir(parents=True)
    (directory / "model.pkl").write_bytes(f"model-{version}".encode())
    (directory / "provenance.json").write_text(
        json.dumps(
            {
                "store_version": version,
                "run_id": run_id,
                "gate_verdict": "GO",
                "criteria_version": "1",
                "gate_report": {
                    "run_id": run_id,
                    "gate_verdict": "GO",
                    "verdict": "GO",
                    "checks": [],
                },
            }
        ),
        encoding="utf-8",
    )


def test_release_artifacts_rejects_partial_model_store(tmp_path):
    _write_store_version(tmp_path, "v1", "run-v1")

    with pytest.raises(RuntimeError, match="partially populated"):
        release_artifacts._stored_versions(tmp_path)


def test_dataset_path_restores_checksum_verified_committed_fallback(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    fallback = raw_dir / "Telco-Customer-Churn-v2.csv"
    content = b"pinned dataset"
    fallback.write_bytes(content)
    (raw_dir / "dataset.csv.dvc").write_text(
        json.dumps({"outs": [{"md5": hashlib.md5(content).hexdigest()}]}),
        encoding="utf-8",
    )

    dataset_path = release_artifacts._dataset_path(tmp_path)

    assert dataset_path.read_bytes() == content


def test_dataset_path_rejects_fallback_with_wrong_checksum(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "Telco-Customer-Churn-v2.csv").write_bytes(b"not the dataset")
    (raw_dir / "dataset.csv.dvc").write_text(
        json.dumps({"outs": [{"md5": "expected-checksum"}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Dataset checksum mismatch"):
        release_artifacts._dataset_path(tmp_path)


def test_release_artifacts_restore_candidate_from_published_v2(tmp_path):
    _write_store_version(tmp_path, "v1", "run-v1")
    _write_store_version(tmp_path, "v2", "run-v2")

    release_artifacts.prepare_release_artifacts(tmp_path)

    assert (tmp_path / "models" / "model.pkl").read_bytes() == b"model-v2"
    assert (
        (tmp_path / "models" / "run_id.txt").read_bytes() == b"run-v2"
    )
    gate = json.loads(
        (tmp_path / "reports" / "gate.json").read_text(encoding="utf-8")
    )
    assert gate["run_id"] == "run-v2"
    assert gate["verdict"] == "GO"
    assert gate["checks"] == []


def test_release_artifacts_reproduce_both_versions_and_restore_params(
    tmp_path,
    monkeypatch,
):
    params_path = tmp_path / "params.yaml"
    original_params = (
        "prepare:\n  random_state: 42\n"
        "train:\n  random_state: 43\n"
    ).encode()
    params_path.write_bytes(original_params)
    (tmp_path / "models").mkdir()
    (tmp_path / "reports").mkdir()
    published_seeds: list[int] = []

    monkeypatch.setattr(
        release_artifacts,
        "_dataset_path",
        lambda _: tmp_path / "dataset.csv",
    )

    def fake_pipeline(root: Path) -> None:
        params = release_artifacts._read_yaml(params_path)
        seed = params["train"]["random_state"]
        published_seeds.append(seed)
        run_id = f"run-{seed}"
        (root / "models" / "model.pkl").write_bytes(f"model-{seed}".encode())
        (root / "models" / "run_id.txt").write_text(run_id, encoding="utf-8")
        (root / "reports" / "gate.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "verdict": "GO",
                    "checks": [{"name": "acceptance", "status": "pass"}],
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(release_artifacts, "_run_pipeline", fake_pipeline)

    release_artifacts.prepare_release_artifacts(tmp_path)

    assert published_seeds == [42, 43]
    assert params_path.read_bytes() == original_params
    provenance = json.loads(
        (tmp_path / "model-store" / "v2" / "provenance.json").read_text(
            encoding="utf-8"
        )
    )
    assert release_artifacts._current_artifacts_match(tmp_path, provenance)


def test_pipeline_uses_local_mlflow_store_without_compose(tmp_path, monkeypatch):
    observed: dict[str, object] = {}

    def fake_run(command, *, cwd, env, check):
        observed.update(command=command, cwd=cwd, env=env, check=check)

    monkeypatch.setattr(release_artifacts.subprocess, "run", fake_run)

    release_artifacts._run_pipeline(tmp_path)

    assert observed["command"] == ["uv", "run", "dvc", "repro", "--force"]
    assert observed["cwd"] == tmp_path
    assert observed["check"] is True
    assert observed["env"]["MLFLOW_TRACKING_URI"] == (
        f"sqlite:///{(tmp_path / 'mlruns' / 'tracking.db').as_posix()}"
    )
    assert (tmp_path / "mlruns").is_dir()
