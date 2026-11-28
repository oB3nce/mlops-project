from __future__ import annotations

from pathlib import Path

from .gate import PROJECT_ROOT, require_go_verdict


def verify_serving_image_inputs(project_root: Path = PROJECT_ROOT) -> str:
    """Require the local model and a GO verdict for that exact training run."""
    model_path = project_root / "models" / "model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Cannot build serving image: model artifact does not exist: {model_path}"
        )

    run_id_path = project_root / "models" / "run_id.txt"
    if not run_id_path.is_file():
        raise FileNotFoundError(
            f"Cannot build serving image: model run ID does not exist: {run_id_path}"
        )
    run_id = run_id_path.read_text(encoding="utf-8").strip()
    if not run_id:
        raise ValueError(f"Cannot build serving image: model run ID is empty: {run_id_path}")

    require_go_verdict(project_root, expected_run_id=run_id)
    return run_id


def main() -> None:
    try:
        run_id = verify_serving_image_inputs()
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"REFUSING to build serving image: {error}") from error
    print(f"Serving image gate check passed for run {run_id}.")


if __name__ == "__main__":
    main()
