from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .gate import PROJECT_ROOT
from .model_store import publish_version


VERSION_SEEDS = {"v1": 42, "v2": 43}


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")
    return value


def _dataset_path(project_root: Path) -> Path:
    dataset_path = project_root / "data" / "raw" / "dataset.csv"
    pointer_path = dataset_path.with_suffix(".csv.dvc")
    pointer = _read_yaml(pointer_path)
    expected_md5 = pointer["outs"][0]["md5"]
    if not dataset_path.is_file():
        fallback_path = project_root / "data" / "raw" / "Telco-Customer-Churn-v2.csv"
        if not fallback_path.is_file():
            raise FileNotFoundError(
                f"Neither DVC data {dataset_path} nor committed fallback "
                f"{fallback_path} exists."
            )
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        dataset_path.write_bytes(fallback_path.read_bytes())

    actual_md5 = hashlib.md5(dataset_path.read_bytes()).hexdigest()
    if actual_md5 != expected_md5:
        raise ValueError(
            f"Dataset checksum mismatch for {dataset_path}: "
            f"expected {expected_md5}, got {actual_md5}."
        )
    return dataset_path


def _stored_versions(project_root: Path) -> dict[str, dict[str, Any]]:
    store = project_root / "model-store"
    present = {version: (store / version).exists() for version in VERSION_SEEDS}
    if any(present.values()) and not all(present.values()):
        raise RuntimeError(
            "model-store is partially populated. Keep both v1 and v2, or "
            "remove the incomplete version directory before regenerating."
        )
    if not any(present.values()):
        return {}

    versions: dict[str, dict[str, Any]] = {}
    for version in VERSION_SEEDS:
        model_path = store / version / "model.pkl"
        provenance_path = store / version / "provenance.json"
        if not model_path.is_file() or not provenance_path.is_file():
            raise FileNotFoundError(
                f"Stored release {version} must contain model.pkl and provenance.json."
            )
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if (
            not isinstance(provenance, dict)
            or provenance.get("store_version") != version
            or provenance.get("gate_verdict") != "GO"
            or not isinstance(provenance.get("run_id"), str)
            or not provenance["run_id"].strip()
        ):
            raise ValueError(f"Stored release {version} has invalid GO provenance.")
        versions[version] = provenance
    return versions


def _current_artifacts_match(project_root: Path, provenance: dict[str, Any]) -> bool:
    model_path = project_root / "models" / "model.pkl"
    run_id_path = project_root / "models" / "run_id.txt"
    gate_path = project_root / "reports" / "gate.json"
    if not all(path.is_file() for path in (model_path, run_id_path, gate_path)):
        return False
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    run_id = run_id_path.read_text(encoding="utf-8").strip()
    return (
        run_id == provenance["run_id"]
        and gate.get("run_id") == run_id
        and gate.get("verdict") == "GO"
    )


def _restore_current_model(
    project_root: Path,
    provenance: dict[str, Any],
) -> None:
    source = project_root / "model-store" / "v2" / "model.pkl"
    gate_report = provenance.get("gate_report")
    if (
        not isinstance(gate_report, dict)
        or gate_report.get("run_id") != provenance["run_id"]
        or gate_report.get("verdict") != provenance["gate_verdict"]
    ):
        raise ValueError(
            "Stored v2 provenance has no matching full gate report; "
            "cannot restore the current model artifacts."
        )
    model_path = project_root / "models" / "model.pkl"
    run_id_path = project_root / "models" / "run_id.txt"
    gate_path = project_root / "reports" / "gate.json"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(source.read_bytes())
    run_id_path.write_text(provenance["run_id"], encoding="utf-8")
    gate_path.write_text(
        json.dumps(gate_report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _set_training_seed(params_path: Path, seed: int) -> None:
    params = _read_yaml(params_path)
    params["train"]["random_state"] = seed
    params_path.write_text(
        yaml.safe_dump(params, sort_keys=False),
        encoding="utf-8",
        newline="\n",
    )


def _run_pipeline(project_root: Path) -> None:
    tracking_db = project_root / "mlruns" / "tracking.db"
    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["MLFLOW_TRACKING_URI"] = f"sqlite:///{tracking_db.as_posix()}"
    environment["MLFLOW_EXPERIMENT_NAME"] = "telco-churn"
    subprocess.run(
        ["uv", "run", "dvc", "repro", "--force"],
        cwd=project_root,
        env=environment,
        check=True,
    )


def prepare_release_artifacts(project_root: Path = PROJECT_ROOT) -> None:
    """Create the gated v1/v2 store and current v2 artifacts from a clean clone."""
    versions = _stored_versions(project_root)
    if versions:
        if not _current_artifacts_match(project_root, versions["v2"]):
            _restore_current_model(project_root, versions["v2"])
        print("Found both GO-gated model-store versions; current image artifacts are ready.")
        return

    _dataset_path(project_root)
    params_path = project_root / "params.yaml"
    original_params = params_path.read_bytes()
    try:
        for version, seed in VERSION_SEEDS.items():
            _set_training_seed(params_path, seed)
            _run_pipeline(project_root)
            provenance = publish_version(version, project_root=project_root)
            print(
                f"Published {version}: gate={provenance['gate_verdict']} "
                f"run_id={provenance['run_id']}"
            )
    finally:
        params_path.write_bytes(original_params)

    if not _current_artifacts_match(
        project_root,
        json.loads(
            (project_root / "model-store" / "v2" / "provenance.json").read_text(
                encoding="utf-8"
            )
        ),
    ):
        raise RuntimeError("The pipeline did not leave current artifacts for v2.")


def main() -> None:
    prepare_release_artifacts()


if __name__ == "__main__":
    main()
