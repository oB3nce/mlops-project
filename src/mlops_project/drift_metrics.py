from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from prometheus_client.core import GaugeMetricFamily, Metric


class DriftMetricsCollector:
    def __init__(self, report_path: Path) -> None:
        self.report_path = report_path

    def collect(self) -> Iterator[Metric]:
        if not self.report_path.is_file():
            available = GaugeMetricFamily(
                "mlops_drift_report_available",
                "Whether a valid drift report is available.",
            )
            available.add_metric([], 0)
            yield available
            return

        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError(f"Drift report must be a JSON object: {self.report_path}")

        available = GaugeMetricFamily(
            "mlops_drift_report_available",
            "Whether a valid drift report is available.",
        )
        available.add_metric([], 1)
        yield available

        values: dict[str, Any] = {
            "mlops_drift_report_timestamp_seconds": report.get(
                "generated_at_epoch"
            ),
            "mlops_drift_psi": report.get("psi"),
            "mlops_drift_threshold": report.get("threshold"),
            "mlops_drift_reference_samples": report.get("reference_samples"),
            "mlops_drift_current_samples": report.get("current_samples"),
            "mlops_drift_min_samples": report.get("min_samples"),
            "mlops_drift_detected": int(report.get("verdict") == "DRIFT"),
            "mlops_drift_insufficient": int(
                report.get("verdict") == "INSUFFICIENT"
            ),
        }
        degradation = report.get("degradation")
        values["mlops_model_degradation_detected"] = int(
            isinstance(degradation, dict) and degradation.get("degradation") is True
        )

        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Drift report field for {name} must be numeric: "
                    f"{self.report_path}"
                )
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"Drift report field for {name} must be finite: "
                    f"{self.report_path}"
                )
            metric = GaugeMetricFamily(name, f"Latest drift report value: {name}.")
            metric.add_metric([], numeric_value)
            yield metric
