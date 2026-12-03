from __future__ import annotations

import argparse
import json
import pickle
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yaml
from evidently import Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp
from sklearn.metrics import f1_score, roc_auc_score

from .config import load_settings
from .prepare import prepare
from .schemas import ModelInputSchema


PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_PATH = PROJECT_ROOT / "drift.yaml"
LOG_DIR = PROJECT_ROOT / "logs"
REQUEST_LOG = LOG_DIR / "requests.jsonl"
PREDICTION_LOG = LOG_DIR / "predictions.jsonl"
EVALUATION_LOG = LOG_DIR / "evaluation-labels.jsonl"
REPORT_DIR = PROJECT_ROOT / "reports"
DRIFT_REPORT_PATH = REPORT_DIR / "drift.json"
LAB_REPORT_HTML = REPORT_DIR / "lab12-drift-report.html"
LAB_REPORT_JSON = REPORT_DIR / "lab12-drift-report.json"
API_URL = "http://127.0.0.1:8000"
GOOD_COHORT = "reference"
DRIFTED_COHORT = "drifted"
COHORT_HEADER = "X-Monitor-Cohort"
EVIDENTLY_THRESHOLD = 0.05


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(policy, dict):
        raise ValueError(f"Drift policy must be a YAML mapping: {path}")

    drift = policy.get("drift")
    degradation = policy.get("degradation")
    actions = policy.get("actions")
    if not isinstance(drift, dict) or not isinstance(degradation, dict):
        raise ValueError("Policy must define drift and degradation mappings.")
    if not isinstance(actions, dict):
        raise ValueError("Policy must define an actions mapping.")
    required_actions = {
        "drift_and_degradation",
        "drift_only",
        "degradation_only",
        "neither",
        "insufficient",
    }
    missing_actions = required_actions.difference(actions)
    if missing_actions:
        raise ValueError(
            "Policy is missing actions: " + ", ".join(sorted(missing_actions))
        )
    if any(
        not isinstance(actions[key], str) or not actions[key].strip()
        for key in required_actions
    ):
        raise ValueError("Every drift action must be a non-empty string.")
    if drift.get("method") != "PSI":
        raise ValueError("drift.method must be PSI.")
    if drift.get("feature") not in ModelInputSchema.to_schema().columns:
        raise ValueError(f"Unknown drift feature: {drift.get('feature')!r}")
    if not 0 < float(drift.get("threshold", 0)) < 1:
        raise ValueError("drift.threshold must be between 0 and 1.")
    if int(drift.get("min_samples", 0)) < 1:
        raise ValueError("drift.min_samples must be positive.")
    if int(drift.get("bins", 0)) < 2:
        raise ValueError("drift.bins must be at least 2.")
    if degradation.get("primary_metric") not in {"f1", "roc_auc"}:
        raise ValueError("degradation.primary_metric must be f1 or roc_auc.")
    if not 0 < float(degradation.get("min_drop", 0)) < 1:
        raise ValueError("degradation.min_drop must be between 0 and 1.")
    synthetic = drift.get("synthetic_cohort")
    if not isinstance(synthetic, dict):
        raise ValueError("drift.synthetic_cohort must be a mapping.")
    if not 0 < float(synthetic.get("reference_quantile", 0)) < 1:
        raise ValueError("reference_quantile must be between 0 and 1.")
    if not 0 < float(synthetic.get("shifted_share", 0)) < 1:
        raise ValueError("shifted_share must be between 0 and 1.")
    if str(actions.get("drift_only", "")).casefold().startswith("page"):
        raise ValueError("Input drift alone must not page; collect labels instead.")
    return policy


def compute_psi(
    reference: pd.Series,
    current: pd.Series,
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    reference_values = pd.to_numeric(reference, errors="coerce").dropna()
    current_values = pd.to_numeric(current, errors="coerce").dropna()
    if reference_values.empty or current_values.empty:
        raise ValueError("PSI requires non-empty numeric windows.")

    edges = np.unique(
        np.quantile(reference_values, np.linspace(0, 1, bins + 1))
    )
    if len(edges) < 2:
        edges = np.array([reference_values.min() - 1, reference_values.max() + 1])
    edges[0] = -np.inf
    edges[-1] = np.inf
    reference_counts = (
        pd.cut(reference_values, edges, include_lowest=True)
        .value_counts(sort=False)
        .to_numpy(dtype=float)
    )
    current_counts = (
        pd.cut(current_values, edges, include_lowest=True)
        .value_counts(sort=False)
        .to_numpy(dtype=float)
    )
    reference_share = np.maximum(reference_counts / reference_counts.sum(), epsilon)
    current_share = np.maximum(current_counts / current_counts.sum(), epsilon)
    return float(
        np.sum((current_share - reference_share) * np.log(current_share / reference_share))
    )


def classify_drift(
    psi: float,
    reference_samples: int,
    current_samples: int,
    policy: dict[str, Any],
) -> str:
    drift_policy = policy["drift"]
    if min(reference_samples, current_samples) < int(drift_policy["min_samples"]):
        return "INSUFFICIENT"
    if psi >= float(drift_policy["threshold"]):
        return "DRIFT"
    return "NO_DRIFT"


def choose_action(
    verdict: str,
    degradation: bool,
    policy: dict[str, Any],
) -> str:
    actions = policy["actions"]
    if verdict == "INSUFFICIENT":
        return actions["insufficient"]
    if verdict == "DRIFT":
        return (
            actions["drift_and_degradation"]
            if degradation
            else actions["drift_only"]
        )
    if verdict == "NO_DRIFT":
        return actions["degradation_only"] if degradation else actions["neither"]
    raise ValueError(f"Unknown drift verdict: {verdict!r}")


def _read_windows() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, str]:
    settings = load_settings(PROJECT_ROOT)
    train_path, test_path, _ = prepare()
    train_frame = pd.read_csv(train_path)
    test_frame = pd.read_csv(test_path)
    train_labels = train_frame.pop(settings.target_column)
    test_labels = test_frame.pop(settings.target_column)
    reference = ModelInputSchema.validate(train_frame)
    heldout = ModelInputSchema.validate(test_frame)

    dvc_data = yaml.safe_load(
        (PROJECT_ROOT / "data" / "raw" / "dataset.csv.dvc").read_text(
            encoding="utf-8"
        )
    )
    return reference, train_labels, heldout, test_labels, dvc_data["outs"][0]["md5"]


def make_cohort(
    heldout: pd.DataFrame,
    labels: pd.Series,
    reference: pd.DataFrame,
    *,
    cohort: str,
    count: int,
    seed: int,
    policy: dict[str, Any],
) -> pd.DataFrame:
    if count < 1:
        raise ValueError("Window size must be positive.")
    labelled = heldout.copy()
    labelled["__actual__"] = labels.to_numpy()
    if cohort == GOOD_COHORT:
        return labelled.sample(
            n=count,
            replace=count > len(labelled),
            random_state=seed,
        ).reset_index(drop=True)
    if cohort != DRIFTED_COHORT:
        raise ValueError(f"Unknown cohort {cohort!r}; use reference or drifted.")

    drift_policy = policy["drift"]
    feature = drift_policy["feature"]
    synthetic = drift_policy["synthetic_cohort"]
    cutoff = reference[feature].quantile(float(synthetic["reference_quantile"]))
    shifted_pool = labelled.loc[labelled[feature] >= cutoff]
    if shifted_pool.empty:
        raise ValueError(f"No held-out rows meet the {feature} drift condition.")
    shifted_count = max(1, round(count * float(synthetic["shifted_share"])))
    normal_count = count - shifted_count
    normal_rows = labelled.sample(
        n=normal_count,
        replace=normal_count > len(labelled),
        random_state=seed,
    )
    shifted_rows = shifted_pool.sample(
        n=shifted_count,
        replace=shifted_count > len(shifted_pool),
        random_state=seed + 100,
    )
    return (
        pd.concat([normal_rows, shifted_rows])
        .sample(frac=1, random_state=seed + 200)
        .reset_index(drop=True)
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as log_file:
        return [json.loads(line) for line in log_file if line.strip()]


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, separators=(",", ":")) + "\n")


def _json_safe_payload(row: pd.Series) -> dict[str, Any]:
    payload = row.drop(labels=["__actual__"], errors="ignore").to_frame().T
    return json.loads(payload.to_json(orient="records", double_precision=15))[0]


def _send_request(
    client: httpx.Client,
    payload: dict[str, Any],
    *,
    cohort: str | None = None,
) -> httpx.Response:
    headers = {COHORT_HEADER: cohort} if cohort in {GOOD_COHORT, DRIFTED_COHORT} else {}
    return client.post("/predict", json=payload, headers=headers)


def request_once(invalid: bool) -> None:
    policy = load_policy()
    reference, _, heldout, labels, _ = _read_windows()
    row = make_cohort(
        heldout,
        labels,
        reference,
        cohort=GOOD_COHORT,
        count=1,
        seed=42,
        policy=policy,
    ).iloc[0]
    payload = _json_safe_payload(row)
    if invalid:
        payload["MonthlyCharges"] = 501.0
    with httpx.Client(base_url=API_URL, timeout=30) as client:
        response = _send_request(client, payload)
    request_id = response.headers.get("x-request-id")
    print(f"HTTP {response.status_code}; x-request-id={request_id}")
    if response.status_code not in ({422} if invalid else {200}):
        raise RuntimeError(f"Unexpected prediction response: {response.text}")


def clear_logs() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for path in (REQUEST_LOG, PREDICTION_LOG, EVALUATION_LOG):
        path.write_text("", encoding="utf-8")
    print(f"Cleared Lab 12 logs in {LOG_DIR}.")


def show_logs(path: Path, limit: int) -> None:
    rows = _read_jsonl(path)
    print(f"{path.name}: {len(rows)} rows")
    for row in rows[-limit:]:
        print(json.dumps(row, ensure_ascii=False))


def _parse_mix(value: str, count: int) -> list[str]:
    ratios = {"valid": 1, "violation": 0}
    if value:
        ratios = {}
        for item in value.split(","):
            name, separator, raw_ratio = item.partition("=")
            if not separator or name not in {"valid", "violation"}:
                raise ValueError(f"Invalid MIX item: {item!r}")
            ratio = int(raw_ratio)
            if ratio < 0:
                raise ValueError("MIX ratios must not be negative.")
            ratios[name] = ratio
    total = sum(ratios.values())
    if total < 1:
        raise ValueError("MIX must request at least one valid or violation request.")
    valid_count = round(count * ratios.get("valid", 0) / total)
    if ratios.get("valid", 0) and valid_count == 0:
        valid_count = 1
    if ratios.get("violation", 0) and valid_count == count:
        valid_count -= 1
    types = ["valid"] * valid_count + ["violation"] * (count - valid_count)
    random.Random(42).shuffle(types)
    return types


def send_traffic(count: int, cohort: str, mix: str, seed: int) -> None:
    policy = load_policy()
    reference, _, heldout, labels, _ = _read_windows()
    rows = make_cohort(
        heldout,
        labels,
        reference,
        cohort=cohort,
        count=count,
        seed=seed,
        policy=policy,
    )
    request_types = _parse_mix(mix, count)
    counts: dict[int, int] = {}
    with httpx.Client(base_url=API_URL, timeout=30) as client:
        for row, request_type in zip(rows.to_dict(orient="records"), request_types):
            payload = _json_safe_payload(pd.Series(row))
            if request_type == "violation":
                payload["MonthlyCharges"] = 501.0
            response = _send_request(
                client,
                payload,
                cohort=cohort if request_type == "valid" else None,
            )
            status_code = response.status_code
            counts[status_code] = counts.get(status_code, 0) + 1
            request_id = response.headers.get("x-request-id")
            if not request_id:
                raise RuntimeError("API response omitted X-Request-ID.")
            if status_code == 200 and request_type == "valid":
                _write_jsonl(
                    EVALUATION_LOG,
                    {
                        "request_id": request_id,
                        "cohort": cohort,
                        "actual": str(row["__actual__"]),
                    },
                )
    print(f"requests={count}; cohort={cohort}; status_counts={counts}")


def _prediction_rows(cohort: str, count: int) -> list[dict[str, Any]]:
    rows = [
        row
        for row in _read_jsonl(PREDICTION_LOG)
        if row.get("route") == "/predict" and row.get("cohort") == cohort
    ]
    if len(rows) < count:
        raise ValueError(
            f"Need {count} {cohort!r} prediction rows; found {len(rows)}. "
            "Run make traffic or make traffic-drift first."
        )
    return rows[-count:]


def _input_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    columns = list(ModelInputSchema.to_schema().columns)
    frame = pd.DataFrame([row["inputs"] for row in rows]).reindex(columns=columns)
    return ModelInputSchema.validate(frame)


def _select_reference(
    mode: str,
    training: pd.DataFrame,
    current_rows: list[dict[str, Any]],
    *,
    seed: int,
    policy: dict[str, Any],
) -> tuple[pd.DataFrame, int]:
    if mode == "pinned":
        return training.copy(), 0
    if mode == "small":
        size = min(50, len(training))
        return training.sample(n=size, random_state=seed).reset_index(drop=True), 0
    if mode == "unfiltered":
        invalid_count = max(1, round(len(training) * 0.2))
        invalid = training.sample(n=invalid_count, random_state=seed).copy()
        invalid[policy["drift"]["feature"]] = 501.0
        return pd.concat([training, invalid], ignore_index=True), invalid_count
    if mode == "log":
        return _input_frame(current_rows), 0
    raise ValueError("REFERENCE must be pinned, unfiltered, small, or log.")


def evaluate_window(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    policy: dict[str, Any],
) -> tuple[float, str]:
    feature = policy["drift"]["feature"]
    score = compute_psi(
        reference[feature],
        current[feature],
        bins=int(policy["drift"]["bins"]),
    )
    verdict = classify_drift(score, len(reference), len(current), policy)
    return score, verdict


def _logged_impact(cohort: str, count: int) -> dict[str, Any]:
    predictions = {
        row["request_id"]: row
        for row in _read_jsonl(PREDICTION_LOG)
        if row.get("cohort") in {GOOD_COHORT, DRIFTED_COHORT}
    }
    labels = [
        row
        for row in _read_jsonl(EVALUATION_LOG)
        if row.get("cohort") == cohort
    ][-count:]
    if len(labels) < count:
        raise ValueError(
            f"Need {count} labeled {cohort!r} predictions; found {len(labels)}."
        )
    missing = [row["request_id"] for row in labels if row["request_id"] not in predictions]
    if missing:
        raise ValueError(f"Missing prediction-log rows for request IDs: {missing[:5]}")
    y_true = [row["actual"] for row in labels]
    prediction_rows = [predictions[row["request_id"]] for row in labels]
    y_pred = [row["prediction"] for row in prediction_rows]
    y_score = [float(row["probability"]) for row in prediction_rows]
    binary_true = [1 if label == "Yes" else 0 for label in y_true]
    return {
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(binary_true, y_score)),
        "samples": len(labels),
    }


def compare_impact(count: int, current_cohort: str) -> dict[str, Any]:
    policy = load_policy()
    reference_metrics = _logged_impact(GOOD_COHORT, count)
    current_metrics = _logged_impact(current_cohort, count)
    metric = policy["degradation"]["primary_metric"]
    drop = reference_metrics[metric] - current_metrics[metric]
    degraded = drop >= float(policy["degradation"]["min_drop"])
    result = {
        "primary_metric": metric,
        "min_drop": float(policy["degradation"]["min_drop"]),
        "reference": reference_metrics,
        "current": current_metrics,
        "drop": drop,
        "degradation": degraded,
    }
    print(
        f"reference f1={reference_metrics['f1']:.4f} "
        f"roc_auc={reference_metrics['roc_auc']:.4f}; "
        f"{current_cohort} f1={current_metrics['f1']:.4f} "
        f"roc_auc={current_metrics['roc_auc']:.4f}"
    )
    print(
        f"{metric} drop={drop:.4f}; "
        f"min_drop={result['min_drop']:.4f}; "
        f"degradation={'YES' if degraded else 'NO'}"
    )
    return result


def run_drift_report(
    cohort: str,
    count: int,
    reference_mode: str,
    seed: int,
    impact: bool,
) -> None:
    policy = load_policy()
    training, _, _, _, dataset_md5 = _read_windows()
    prediction_rows = _prediction_rows(cohort, count)
    current = _input_frame(prediction_rows)
    reference, invalid_reference_rows = _select_reference(
        reference_mode,
        training,
        prediction_rows,
        seed=seed,
        policy=policy,
    )
    psi, verdict = evaluate_window(reference, current, policy)
    impact_result = compare_impact(count, cohort) if impact else None
    degradation = bool(impact_result and impact_result["degradation"])
    if impact_result and verdict != "INSUFFICIENT":
        if verdict == "DRIFT" and degradation:
            overall_verdict = "DRIFT_AND_DEGRADATION"
        elif verdict == "DRIFT":
            overall_verdict = "DRIFT_ONLY"
        elif degradation:
            overall_verdict = "DEGRADATION_ONLY"
        else:
            overall_verdict = "NO_DRIFT_OR_DEGRADATION"
    else:
        overall_verdict = verdict
    action = choose_action(verdict, degradation, policy)

    snapshot = Report(
        metrics=[DataDriftPreset(threshold=EVIDENTLY_THRESHOLD)],
        metadata={"cohort": cohort, "reference": reference_mode},
    ).run(current_data=current, reference_data=reference)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(LAB_REPORT_HTML))
    LAB_REPORT_JSON.write_text(snapshot.json(), encoding="utf-8")
    report_data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generated_at_epoch": datetime.now(timezone.utc).timestamp(),
        "dataset_md5": dataset_md5,
        "cohort": cohort,
        "reference": reference_mode,
        "feature": policy["drift"]["feature"],
        "method": "PSI",
        "psi": psi,
        "threshold": float(policy["drift"]["threshold"]),
        "min_samples": int(policy["drift"]["min_samples"]),
        "reference_samples": len(reference),
        "current_samples": len(current),
        "invalid_reference_rows": invalid_reference_rows,
        "verdict": verdict,
        "degradation": impact_result,
        "overall_verdict": overall_verdict,
        "action": action,
    }
    temporary_path = DRIFT_REPORT_PATH.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    temporary_path.replace(DRIFT_REPORT_PATH)
    print(
        f"cohort={cohort} reference={reference_mode} "
        f"reference_n={len(reference)} current_n={len(current)} "
        f"{policy['drift']['feature']}_PSI={psi:.4f} "
        f"threshold={policy['drift']['threshold']:.4f} "
        f"min_samples={policy['drift']['min_samples']} verdict={verdict}"
    )
    if invalid_reference_rows:
        print(f"reference includes {invalid_reference_rows} contract-invalid rows.")
    if impact_result:
        print(f"overall_verdict={overall_verdict}; action={action}")
    else:
        print(f"action={action}")
    print(f"Evidently report: {LAB_REPORT_HTML}")


def sample_size_experiment() -> None:
    policy = load_policy()
    training, _, heldout, labels, _ = _read_windows()
    feature = policy["drift"]["feature"]
    print(f"feature={feature}; K-S samples are equal-sized; PSI bins={policy['drift']['bins']}")
    print("n\tKS_p_value\tPSI")
    for count in (50, 100, 300, 800):
        current = make_cohort(
            heldout,
            labels,
            training,
            cohort=DRIFTED_COHORT,
            count=count,
            seed=1,
            policy=policy,
        )
        reference_sample = training.sample(n=count, random_state=10)
        p_value = ks_2samp(
            reference_sample[feature],
            current[feature],
        ).pvalue
        psi = compute_psi(
            training[feature],
            current[feature],
            bins=int(policy["drift"]["bins"]),
        )
        print(f"{count}\t{p_value:.8g}\t{psi:.4f}")


def calibrate_experiment() -> None:
    policy = load_policy()
    training, _, heldout, labels, _ = _read_windows()
    with (PROJECT_ROOT / "models" / "model.pkl").open("rb") as model_file:
        model = pickle.load(model_file)
    print("cohort\tn\tseed\tMonthlyCharges_PSI\tweighted_F1")
    for cohort in (GOOD_COHORT, DRIFTED_COHORT):
        for count in (100, 300, 800):
            for seed in (1, 2, 3):
                rows = make_cohort(
                    heldout,
                    labels,
                    training,
                    cohort=cohort,
                    count=count,
                    seed=seed,
                    policy=policy,
                )
                score = compute_psi(
                    training[policy["drift"]["feature"]],
                    rows[policy["drift"]["feature"]],
                    bins=int(policy["drift"]["bins"]),
                )
                predictions = model.predict(rows.drop(columns=["__actual__"]))
                f1 = f1_score(
                    rows["__actual__"],
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
                print(f"{cohort}\t{count}\t{seed}\t{score:.4f}\t{f1:.4f}")


def check_insufficient() -> None:
    policy = load_policy()
    training, _, heldout, labels, _ = _read_windows()
    current = make_cohort(
        heldout,
        labels,
        training,
        cohort=GOOD_COHORT,
        count=50,
        seed=1,
        policy=policy,
    )
    psi, verdict = evaluate_window(training, current, policy)
    if verdict != "INSUFFICIENT":
        raise AssertionError(f"50 rows must be insufficient, got {verdict}.")
    print(
        f"current_n={len(current)} min_samples={policy['drift']['min_samples']} "
        f"PSI={psi:.4f} verdict=INSUFFICIENT"
    )


def check_contract() -> None:
    policy = load_policy()
    training, _, heldout, labels, _ = _read_windows()
    drifted = make_cohort(
        heldout,
        labels,
        training,
        cohort=DRIFTED_COHORT,
        count=800,
        seed=1,
        policy=policy,
    )
    features = ModelInputSchema.validate(drifted.drop(columns=["__actual__"]))
    psi = compute_psi(
        training[policy["drift"]["feature"]],
        features[policy["drift"]["feature"]],
        bins=int(policy["drift"]["bins"]),
    )
    if psi < float(policy["drift"]["threshold"]):
        raise AssertionError("Synthetic drift cohort did not cross the PSI threshold.")
    print(
        f"contract=PASS; feature={policy['drift']['feature']} PSI={psi:.4f}; "
        f"threshold={policy['drift']['threshold']:.4f}"
    )


def validate_policy() -> None:
    policy = load_policy()
    print(
        f"drift={policy['drift']['feature']} PSI>={policy['drift']['threshold']} "
        f"min_samples={policy['drift']['min_samples']}; "
        f"degradation={policy['degradation']['primary_metric']} "
        f"drop>={policy['degradation']['min_drop']}; "
        f"drift_only={policy['actions']['drift_only']}"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the HW4 Lab 12 drift monitor.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("clear-logs")

    request_parser = commands.add_parser("request")
    request_parser.add_argument("--invalid", action="store_true")

    logs_parser = commands.add_parser("api-logs")
    logs_parser.add_argument("--limit", type=int, default=50)
    prediction_parser = commands.add_parser("predictions-head")
    prediction_parser.add_argument("--limit", type=int, default=20)

    traffic_parser = commands.add_parser("traffic")
    traffic_parser.add_argument("--count", type=int, default=200)
    traffic_parser.add_argument("--mix", default="valid=1,violation=0")
    traffic_parser.add_argument("--seed", type=int, default=42)
    traffic_parser.add_argument("--cohort", choices=(GOOD_COHORT,), default=GOOD_COHORT)

    drift_traffic_parser = commands.add_parser("traffic-drift")
    drift_traffic_parser.add_argument("--count", type=int, default=800)
    drift_traffic_parser.add_argument("--seed", type=int, default=1)

    report_parser = commands.add_parser("drift-report")
    report_parser.add_argument(
        "--cohort",
        choices=(GOOD_COHORT, DRIFTED_COHORT),
        default=GOOD_COHORT,
    )
    report_parser.add_argument("--count", type=int, default=800)
    report_parser.add_argument(
        "--reference",
        choices=("pinned", "unfiltered", "small", "log"),
        default="pinned",
    )
    report_parser.add_argument("--seed", type=int, default=1)
    report_parser.add_argument("--impact", action="store_true")

    commands.add_parser("drift-sample-size")
    commands.add_parser("drift-calibrate")
    commands.add_parser("drift-policy")
    commands.add_parser("drift-insufficient")
    impact_parser = commands.add_parser("drift-impact")
    impact_parser.add_argument("--count", type=int, default=800)
    commands.add_parser("drift-vs-contract")
    commands.add_parser("drift-open")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "clear-logs":
        clear_logs()
    elif args.command == "request":
        request_once(args.invalid)
    elif args.command == "api-logs":
        show_logs(REQUEST_LOG, args.limit)
    elif args.command == "predictions-head":
        show_logs(PREDICTION_LOG, args.limit)
    elif args.command == "traffic":
        send_traffic(args.count, args.cohort, args.mix, args.seed)
    elif args.command == "traffic-drift":
        send_traffic(args.count, DRIFTED_COHORT, "valid=1,violation=0", args.seed)
    elif args.command == "drift-report":
        run_drift_report(
            args.cohort,
            args.count,
            args.reference,
            args.seed,
            args.impact,
        )
    elif args.command == "drift-sample-size":
        sample_size_experiment()
    elif args.command == "drift-calibrate":
        calibrate_experiment()
    elif args.command == "drift-policy":
        validate_policy()
    elif args.command == "drift-insufficient":
        check_insufficient()
    elif args.command == "drift-impact":
        compare_impact(args.count, DRIFTED_COHORT)
    elif args.command == "drift-vs-contract":
        check_contract()
    elif args.command == "drift-open":
        import webbrowser

        webbrowser.open(LAB_REPORT_HTML.resolve().as_uri())


if __name__ == "__main__":
    main()
