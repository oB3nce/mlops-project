from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .gate import PROJECT_ROOT


MODEL_FILE = "model.pkl"
PROVENANCE_FILE = "provenance.json"
VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as json_file:
        value = json.load(json_file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _validate_version(version: str) -> None:
    if VERSION_PATTERN.fullmatch(version) is None:
        raise ValueError(
            "Version must start with a letter or digit and contain only "
            "letters, digits, dots, underscores, or hyphens."
        )


def publish_version(
    version: str,
    *,
    project_root: Path = PROJECT_ROOT,
    force: bool = False,
) -> dict[str, Any]:
    """Copy the current model into a new store directory with gate provenance."""
    _validate_version(version)
    model_path = project_root / "models" / MODEL_FILE
    run_id_path = project_root / "models" / "run_id.txt"
    gate_path = project_root / "reports" / "gate.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact does not exist: {model_path}")
    if not run_id_path.is_file():
        raise FileNotFoundError(f"Model run ID file does not exist: {run_id_path}")
    if not gate_path.is_file():
        raise FileNotFoundError(f"Gate report does not exist: {gate_path}")

    run_id = run_id_path.read_text(encoding="utf-8").strip()
    if not run_id:
        raise ValueError(f"Model run ID file is empty: {run_id_path}")
    gate = _read_json(gate_path)
    gate_run_id = gate.get("run_id")
    if gate_run_id != run_id:
        raise RuntimeError(
            f"Cannot publish {version}: gate report run ID {gate_run_id!r} "
            f"does not match model run ID {run_id!r}."
        )

    verdict = gate.get("verdict")
    if not isinstance(verdict, str) or not verdict.strip():
        raise ValueError(f"Gate report has no verdict: {gate_path}")
    if verdict != "GO" and not force:
        raise RuntimeError(
            f"REFUSING to publish {version}: the recorded gate verdict is "
            f"{verdict!r}. Only a GO model may be published; pass --force to override."
        )

    store_root = project_root / "model-store"
    store_root.mkdir(parents=True, exist_ok=True)
    target = store_root / version
    if target.exists():
        raise FileExistsError(f"Model store version already exists: {target}")

    provenance = {
        "store_version": version,
        "run_id": run_id,
        "gate_verdict": verdict,
        "criteria_version": gate.get("criteria_version"),
        "gate_report": gate,
    }
    with tempfile.TemporaryDirectory(prefix=f".{version}-", dir=store_root) as staging:
        staging_path = Path(staging)
        shutil.copy2(model_path, staging_path / MODEL_FILE)
        (staging_path / PROVENANCE_FILE).write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        staging_path.rename(target)

    return provenance


def list_versions(project_root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    store_root = project_root / "model-store"
    if not store_root.is_dir():
        return []

    versions = []
    for version_path in sorted(path for path in store_root.iterdir() if path.is_dir()):
        model_path = version_path / MODEL_FILE
        provenance_path = version_path / PROVENANCE_FILE
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file is missing from store version: {model_path}")
        if not provenance_path.is_file():
            raise FileNotFoundError(
                f"Provenance file is missing from store version: {provenance_path}"
            )
        provenance = _read_json(provenance_path)
        versions.append(
            {
                "version": version_path.name,
                "has_model": True,
                "gate_verdict": provenance.get("gate_verdict"),
                "run_id": provenance.get("run_id"),
            }
        )
    return versions


def _require_keys(value: Any, keys: set[str], section: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"release.yaml section {section!r} must be a mapping.")
    if set(value) != keys:
        raise ValueError(
            f"release.yaml section {section!r} must contain exactly {sorted(keys)}."
        )
    return value


def _require_conditions(value: Any, section: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"release.yaml section {section!r} must be a non-empty list.")
    if any(not isinstance(condition, str) or not condition.strip() for condition in value):
        raise ValueError(f"Every release condition in {section!r} must be non-empty text.")
    return value


def check_release_plan(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Validate the Lab 10 release.yaml shape and both published GO versions."""
    release_path = project_root / "release.yaml"
    if not release_path.is_file():
        raise FileNotFoundError(f"Release plan does not exist: {release_path}")
    with release_path.open(encoding="utf-8") as release_file:
        plan = yaml.safe_load(release_file)
    if not isinstance(plan, dict):
        raise ValueError(f"Release plan must be a YAML mapping: {release_path}")
    expected_top_level = {"model", "strategy", "canary", "smoke", "load", "promote", "rollback"}
    if set(plan) != expected_top_level:
        raise ValueError(
            f"release.yaml must contain exactly {sorted(expected_top_level)}."
        )

    model = _require_keys(plan["model"], {"candidate", "replaces"}, "model")
    candidate = model["candidate"]
    replaces = model["replaces"]
    if not isinstance(candidate, str) or not isinstance(replaces, str):
        raise ValueError("release.yaml model versions must be strings.")
    if candidate == replaces:
        raise ValueError("release.yaml candidate must differ from the version it replaces.")
    if plan["strategy"] != "canary":
        raise ValueError("release.yaml strategy must be 'canary'.")

    canary = _require_keys(plan["canary"], {"percent"}, "canary")
    percent = canary["percent"]
    if isinstance(percent, bool) or not isinstance(percent, int) or not 1 <= percent <= 50:
        raise ValueError("release.yaml canary.percent must be an integer from 1 to 50.")

    smoke = _require_keys(plan["smoke"], {"min_probability_spread"}, "smoke")
    spread = smoke["min_probability_spread"]
    if isinstance(spread, bool) or not isinstance(spread, (int, float)) or not 0 <= spread <= 1:
        raise ValueError("release.yaml smoke.min_probability_spread must be between 0 and 1.")

    load = _require_keys(
        plan["load"],
        {"expected_rps", "max_p95_ms", "max_error_rate"},
        "load",
    )
    for key in ("expected_rps", "max_p95_ms"):
        value = load[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"release.yaml load.{key} must be greater than zero.")
    error_rate = load["max_error_rate"]
    if (
        isinstance(error_rate, bool)
        or not isinstance(error_rate, (int, float))
        or not 0 <= error_rate <= 1
    ):
        raise ValueError("release.yaml load.max_error_rate must be between 0 and 1.")

    promote = _require_keys(plan["promote"], {"when"}, "promote")
    rollback = _require_keys(plan["rollback"], {"when"}, "rollback")
    _require_conditions(promote["when"], "promote.when")
    _require_conditions(rollback["when"], "rollback.when")

    versions = {row["version"]: row for row in list_versions(project_root)}
    for version in (candidate, replaces):
        if version not in versions:
            raise ValueError(f"release.yaml references unpublished model version {version!r}.")
        if versions[version]["gate_verdict"] != "GO":
            raise ValueError(
                f"release.yaml model version {version!r} does not have a GO verdict."
            )
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish and inspect model-store versions.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    publish_parser = subparsers.add_parser("publish")
    publish_parser.add_argument("--version", required=True)
    publish_parser.add_argument("--force", action="store_true")
    subparsers.add_parser("list")
    subparsers.add_parser("release-check")
    args = parser.parse_args()

    if args.command == "publish":
        provenance = publish_version(args.version, force=args.force)
        print(
            f"Published {provenance['store_version']}: "
            f"run_id={provenance['run_id']} gate={provenance['gate_verdict']}"
        )
    elif args.command == "list":
        rows = list_versions()
        if not rows:
            print("Model store is empty.")
        else:
            for row in rows:
                print(
                    f"{row['version']}: gate={row['gate_verdict']} "
                    f"run_id={row['run_id']} model={'yes' if row['has_model'] else 'no'}"
                )
    else:
        plan = check_release_plan()
        print(
            f"Release plan valid: {plan['model']['replaces']} -> "
            f"{plan['model']['candidate']} at {plan['canary']['percent']}% canary."
        )


if __name__ == "__main__":
    main()
