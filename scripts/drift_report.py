from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset

from mlops_project.config import load_settings
from mlops_project.prepare import prepare
from mlops_project.schemas import ModelInputSchema


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DRIFT_THRESHOLD = 0.05


def main() -> None:
    settings = load_settings(PROJECT_ROOT)
    train_path, test_path, _ = prepare()
    reference_frame = pd.read_csv(train_path)
    current_frame = pd.read_csv(test_path)
    reference_labels = reference_frame.pop(settings.target_column)
    current_labels = current_frame.pop(settings.target_column)
    reference = ModelInputSchema.validate(reference_frame)
    current = ModelInputSchema.validate(current_frame)

    dvc_data = yaml.safe_load(
        (PROJECT_ROOT / "data" / "raw" / "dataset.csv.dvc").read_text(
            encoding="utf-8"
        )
    )
    dataset_md5 = dvc_data["outs"][0]["md5"]
    snapshot = Report(
        metrics=[DataDriftPreset(threshold=DRIFT_THRESHOLD)]
    ).run(current_data=current, reference_data=reference)

    output_dir = PROJECT_ROOT / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_dir / "drift-report.html"))
    (output_dir / "drift-report.json").write_text(
        snapshot.json(),
        encoding="utf-8",
    )

    print(
        f"reference: {len(reference)} training rows; "
        f"dataset DVC md5={dataset_md5}"
    )
    print(f"current: {len(current)} held-out rows; threshold={DRIFT_THRESHOLD}")
    print("feature\tmethod\tscore\tresult")
    feature_metrics = [
        metric
        for metric in snapshot.dict()["metrics"]
        if metric["config"]["type"] == "evidently:metric_v2:ValueDrift"
    ]
    for metric in feature_metrics:
        config = metric["config"]
        score = metric["value"]
        result = "DRIFT" if score >= DRIFT_THRESHOLD else "no drift"
        print(
            f"{config['column']}\t{config['method']}\t{score:.4f}\t{result}"
        )

    if not reference_labels.size or not current_labels.size:
        raise ValueError("Both drift windows must retain target labels.")
    print(f"reports: {output_dir / 'drift-report.html'}")


if __name__ == "__main__":
    main()
