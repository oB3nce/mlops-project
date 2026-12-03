from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import time
import urllib.parse
from typing import Any

import yaml

from .gate import PROJECT_ROOT
from .smoke import BEHAVIOR_RECORDS, EndpointTransport, run_smoke_checks


SERVICE_NAME = "telco-churn"
NAMESPACE = "default"
IMAGE = "mlops-project-api:hw4"
INGRESS_NAMESPACE = "istio-system"
INGRESS_SERVICE = "knative-local-gateway"
INGRESS_LOCAL_PORT = 5550


def _kubectl(*args: str) -> str:
    result = subprocess.run(
        ["kubectl", *args],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.strip()


def _kubectl_json(*args: str) -> dict[str, Any]:
    output = _kubectl(*args)
    value = json.loads(output)
    if not isinstance(value, dict):
        raise ValueError(f"kubectl returned non-object JSON for {args!r}.")
    return value


def _isvc() -> dict[str, Any]:
    return _kubectl_json(
        "get",
        "inferenceservice",
        SERVICE_NAME,
        "--namespace",
        NAMESPACE,
        "-o",
        "json",
    )


def _predictor_status(isvc: dict[str, Any]) -> dict[str, Any]:
    status = isvc.get("status", {})
    components = status.get("components", {})
    predictor = components.get("predictor", {})
    if not isinstance(predictor, dict):
        raise RuntimeError("InferenceService status has no predictor component.")
    return predictor


def _revision_model_version(revision_name: str) -> str:
    revision = _kubectl_json(
        "get",
        "revision",
        revision_name,
        "--namespace",
        NAMESPACE,
        "-o",
        "json",
    )
    spec = revision.get("spec", {})
    for container in spec.get("containers", []):
        for variable in container.get("env", []):
            if variable.get("name") == "MODEL_PATH":
                model_path = variable.get("value", "")
                path_parts = model_path.split("/")
                if len(path_parts) >= 3 and path_parts[-2] in {"v1", "v2"}:
                    return path_parts[-2]
    return "unknown"


def _traffic_rows(isvc: dict[str, Any]) -> list[dict[str, Any]]:
    traffic = _predictor_status(isvc).get("traffic", [])
    if not isinstance(traffic, list):
        raise RuntimeError("InferenceService predictor traffic status is not a list.")
    rows = []
    for item in traffic:
        if not isinstance(item, dict):
            continue
        revision_name = item.get("revisionName")
        if not isinstance(revision_name, str) or not revision_name:
            continue
        rows.append(
            {
                "version": _revision_model_version(revision_name),
                "revision": revision_name,
                "percent": int(item.get("percent", 0)),
                "tag": item.get("tag"),
                "url": item.get("url"),
            }
        )
    return rows


def _wait_ready(timeout: int = 600) -> dict[str, Any]:
    _kubectl(
        "wait",
        "--namespace",
        NAMESPACE,
        "--for=condition=Ready",
        f"inferenceservice/{SERVICE_NAME}",
        f"--timeout={timeout}s",
    )
    return _isvc()


def _wait_for_percent(version: str, percent: int, timeout: int = 180) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    last_rows: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        last_rows = _traffic_rows(_isvc())
        actual = sum(
            row["percent"] for row in last_rows if row["version"] == version
        )
        if actual == percent:
            return last_rows
        time.sleep(2)
    raise TimeoutError(
        f"Timed out waiting for {version} to receive {percent}% traffic; "
        f"last status was {last_rows!r}."
    )


def _start_ingress_port_forward() -> subprocess.Popen[bytes]:
    process = subprocess.Popen(
        [
            "kubectl",
            "port-forward",
            "--namespace",
            INGRESS_NAMESPACE,
            f"service/{INGRESS_SERVICE}",
            f"{INGRESS_LOCAL_PORT}:80",
        ],
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("kubectl port-forward exited before opening its port.")
        try:
            with socket.create_connection(
                ("127.0.0.1", INGRESS_LOCAL_PORT),
                timeout=0.25,
            ):
                return process
        except OSError:
            time.sleep(0.25)
    process.terminate()
    process.wait(timeout=5)
    raise TimeoutError("Timed out waiting for the Istio ingress port-forward.")


def _run_candidate_smoke(version: str, expected_tag: str = "latest") -> bool:
    isvc = _isvc()
    candidate = next(
        (
            row
            for row in _traffic_rows(isvc)
            if row["version"] == version and row["tag"] == expected_tag
        ),
        None,
    )
    if candidate is None or not isinstance(candidate.get("url"), str):
        raise RuntimeError(
            f"No {expected_tag!r} tagged route for model version {version!r} "
            "is present in the InferenceService status."
        )
    hostname = urllib.parse.urlparse(candidate["url"]).hostname
    if not hostname:
        raise RuntimeError(f"Invalid candidate route URL: {candidate['url']!r}")

    forward = _start_ingress_port_forward()
    try:
        results = run_smoke_checks(
            EndpointTransport(
                f"http://127.0.0.1:{INGRESS_LOCAL_PORT}",
                timeout=15,
                host_header=hostname,
            ),
            version,
        )
    finally:
        forward.terminate()
        forward.wait(timeout=5)

    failed = [check for check in results if not check.passed]
    for check in results:
        status = "PASS" if check.passed else "FAIL"
        print(f"{check.name}: {status} - {check.detail}")
    if failed:
        print(f"Canary shift stopped: {len(failed)} smoke check(s) failed.")
        return False
    print(f"Canary smoke passed for {version} at {candidate['url']}.")
    return True


def _patch_canary_percent(percent: int) -> None:
    patch = json.dumps(
        {"spec": {"predictor": {"canaryTrafficPercent": percent}}},
        separators=(",", ":"),
    )
    _kubectl(
        "patch",
        "inferenceservice",
        SERVICE_NAME,
        "--namespace",
        NAMESPACE,
        "--type=merge",
        f"--patch={patch}",
    )


def _load_canary_percent() -> int:
    release_path = PROJECT_ROOT / "release.yaml"
    with release_path.open(encoding="utf-8") as release_file:
        release = yaml.safe_load(release_file)
    percent = release["canary"]["percent"]
    if isinstance(percent, bool) or not isinstance(percent, int) or not 1 <= percent <= 50:
        raise ValueError("release.yaml canary.percent must be an integer from 1 to 50.")
    return percent


def _service_url() -> str:
    url = _predictor_status(_isvc()).get("address", {}).get("url")
    if not isinstance(url, str) or not url.startswith("http"):
        raise RuntimeError("InferenceService has no internal predictor address.")
    return url.rstrip("/")


def _run_measurement_in_cluster(count: int) -> None:
    if count <= 0:
        raise ValueError("Request count must be greater than zero.")
    measure_url = _service_url()
    pod_name = f"hw4-split-measure-{int(time.time())}"
    command = [
        "kubectl",
        "run",
        pod_name,
        "--namespace",
        NAMESPACE,
        "--rm",
        "--attach=true",
        "--restart=Never",
        f"--image={IMAGE}",
        "--image-pull-policy=IfNotPresent",
        "--command",
        "--",
        "python",
        "-m",
        "mlops_project.kserve_rollout",
        "measure-internal",
        "--count",
        str(count),
        "--url",
        measure_url,
    ]
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode:
        raise RuntimeError(
            f"In-cluster measurement pod failed with exit code {result.returncode}."
        )


def _measure_in_cluster(count: int, url: str) -> None:
    counts: dict[str, int] = {}
    predictions: dict[str, int] = {}
    status_counts: dict[int, int] = {}
    latencies: list[float] = []
    transport = EndpointTransport(url, timeout=20)
    for index in range(count):
        _, record, _ = BEHAVIOR_RECORDS[index % len(BEHAVIOR_RECORDS)]
        started = time.perf_counter()
        response = transport.post("/predict", record)
        latencies.append((time.perf_counter() - started) * 1000)
        status_counts[response.status_code] = (
            status_counts.get(response.status_code, 0) + 1
        )
        if response.status_code != 200:
            continue
        if not isinstance(response.payload, dict):
            raise ValueError(
                f"Request {index + 1}/{count} returned an invalid response: "
                f"{response.payload!r}"
            )
        version = response.payload.get("model_version")
        prediction = response.payload.get("prediction")
        if not isinstance(version, str) or not version:
            raise ValueError(f"Request {index + 1} has no model_version in its response.")
        if not isinstance(prediction, str) or not prediction:
            raise ValueError(f"Request {index + 1} has no prediction in its response.")
        counts[version] = counts.get(version, 0) + 1
        predictions[prediction] = predictions.get(prediction, 0) + 1

    print(f"Requests sent inside cluster: {count}")
    print(
        "HTTP status counts: "
        + json.dumps(
            {str(status): total for status, total in sorted(status_counts.items())},
            sort_keys=True,
        )
    )
    non_2xx = sum(
        total for status, total in status_counts.items() if not 200 <= status < 300
    )
    server_errors = sum(
        total for status, total in status_counts.items() if 500 <= status < 600
    )
    print(
        f"HTTP errors: {non_2xx}/{count} ({non_2xx / count:.2%}); "
        f"5xx: {server_errors}"
    )
    p95_index = max(0, math.ceil(0.95 * len(latencies)) - 1)
    print(f"p95 request latency: {sorted(latencies)[p95_index]:.2f} ms")
    for version, total in sorted(counts.items()):
        print(f"model version {version}: {total} requests")
    print(f"prediction counts: {json.dumps(predictions, sort_keys=True)}")
    if non_2xx:
        raise RuntimeError(f"{non_2xx} of {count} in-cluster requests were not 2xx.")


def _show_status() -> None:
    isvc = _isvc()
    print(
        _kubectl(
            "get",
            "inferenceservice",
            SERVICE_NAME,
            "--namespace",
            NAMESPACE,
            "-o",
            "wide",
        )
    )
    for row in _traffic_rows(isvc):
        print(
            f"{row['version']}: {row['percent']}% "
            f"revision={row['revision']} tag={row['tag']}"
        )


def _show_health() -> None:
    url = _predictor_status(_isvc()).get("address", {}).get("url")
    if not isinstance(url, str):
        raise RuntimeError("InferenceService has no external URL.")
    hostname = urllib.parse.urlparse(url).hostname
    if not hostname:
        raise RuntimeError(f"Invalid InferenceService URL: {url!r}")
    forward = _start_ingress_port_forward()
    try:
        response = EndpointTransport(
            f"http://127.0.0.1:{INGRESS_LOCAL_PORT}",
            timeout=15,
            host_header=hostname,
        ).get("/health")
    finally:
        forward.terminate()
        forward.wait(timeout=5)
    print(json.dumps(response.payload, indent=2, sort_keys=True))
    if response.status_code != 200:
        raise RuntimeError(f"Health endpoint returned HTTP {response.status_code}.")


def _wait_for_initial_ready() -> None:
    isvc = _wait_ready()
    print(
        f"InferenceService ready: "
        f"{isvc.get('status', {}).get('url', '<no URL>')}"
    )
    _show_status()


def _shift() -> None:
    percent = _load_canary_percent()
    canary = _predictor_status(_isvc()).get("latestReadyRevision")
    if not isinstance(canary, str) or not canary:
        raise RuntimeError("No ready canary revision is recorded in InferenceService status.")
    version = _revision_model_version(canary)
    if version != "v2":
        raise RuntimeError(
            f"Latest ready revision is model {version!r}, expected candidate 'v2'."
        )
    if not _run_candidate_smoke(version):
        raise SystemExit(1)
    _patch_canary_percent(percent)
    rows = _wait_for_percent(version, percent)
    print(f"Canary traffic shifted to {version} at {percent}%.")
    for row in rows:
        print(f"{row['version']}: {row['percent']}% revision={row['revision']}")


def _rollback() -> None:
    started = time.perf_counter()
    _patch_canary_percent(0)
    rows = _wait_for_percent("v2", 0)
    elapsed = time.perf_counter() - started
    print(f"Rollback completed in {elapsed:.2f} seconds.")
    for row in rows:
        print(f"{row['version']}: {row['percent']}% revision={row['revision']}")


def _promote() -> None:
    expected_percent = _load_canary_percent()
    rows = _traffic_rows(_isvc())
    actual_percent = sum(
        row["percent"] for row in rows if row["version"] == "v2"
    )
    if actual_percent != expected_percent:
        raise RuntimeError(
            f"Cannot promote v2: expected its canary at {expected_percent}%, "
            f"currently {actual_percent}%."
        )
    if not _run_candidate_smoke("v2"):
        raise SystemExit(1)
    _patch_canary_percent(100)
    rows = _wait_for_percent("v2", 100)
    print("Promoted v2 to 100% traffic.")
    for row in rows:
        print(f"{row['version']}: {row['percent']}% revision={row['revision']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run local KServe rollout operations.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("wait-ready")
    subparsers.add_parser("status")
    subparsers.add_parser("health")
    subparsers.add_parser("shift")
    subparsers.add_parser("promote")
    subparsers.add_parser("rollback")

    measure_parser = subparsers.add_parser("measure")
    measure_parser.add_argument("--count", type=int, default=200)

    internal_parser = subparsers.add_parser("measure-internal")
    internal_parser.add_argument("--count", type=int, required=True)
    internal_parser.add_argument("--url", required=True)

    args = parser.parse_args(argv)
    if args.command == "wait-ready":
        _wait_for_initial_ready()
    elif args.command == "status":
        _show_status()
    elif args.command == "health":
        _show_health()
    elif args.command == "shift":
        _shift()
    elif args.command == "rollback":
        _rollback()
    elif args.command == "promote":
        _promote()
    elif args.command == "measure":
        _run_measurement_in_cluster(args.count)
    else:
        _measure_in_cluster(args.count, args.url)


if __name__ == "__main__":
    main()
