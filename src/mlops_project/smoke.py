from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlparse

from .api import create_app
from .gate import PROJECT_ROOT

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


BEHAVIOR_RECORDS: tuple[tuple[str, dict[str, object], str], ...] = (
    (
        "head-no",
        {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 34,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "Yes",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 56.95,
            "TotalCharges": 1889.5,
        },
        "No",
    ),
    (
        "tail-yes",
        {
            "gender": "Male",
            "SeniorCitizen": 1,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 4,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 74.4,
            "TotalCharges": 306.6,
        },
        "Yes",
    ),
)


@dataclass(frozen=True)
class SmokeResponse:
    status_code: int
    payload: object


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


class SmokeTransport(Protocol):
    def get(self, path: str) -> SmokeResponse: ...

    def post(self, path: str, payload: dict[str, object]) -> SmokeResponse: ...


class TestClientTransport:
    def __init__(self, client: TestClient) -> None:
        self._client = client

    def get(self, path: str) -> SmokeResponse:
        response = self._client.get(path)
        return SmokeResponse(response.status_code, response.json())

    def post(self, path: str, payload: dict[str, object]) -> SmokeResponse:
        response = self._client.post(path, json=payload)
        return SmokeResponse(response.status_code, response.json())


class EndpointTransport:
    def __init__(
        self,
        base_url: str,
        timeout: float,
        host_header: str | None = None,
    ) -> None:
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("--url must be an absolute http:// or https:// URL.")
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._host_header = host_header

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> SmokeResponse:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._base_url + path,
            data=body,
            headers={
                **({"Content-Type": "application/json"} if body is not None else {}),
                **({"Host": self._host_header} if self._host_header else {}),
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                status_code = response.status
                response_body = response.read()
        except urllib.error.HTTPError as error:
            status_code = error.code
            response_body = error.read()
        return SmokeResponse(
            status_code=status_code,
            payload=json.loads(response_body.decode("utf-8")),
        )

    def get(self, path: str) -> SmokeResponse:
        return self._request("GET", path)

    def post(self, path: str, payload: dict[str, object]) -> SmokeResponse:
        return self._request("POST", path, payload)


def _as_object(payload: object, check_name: str) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise ValueError(f"{check_name}: expected a JSON object response.")
    return payload


def _run_check(name: str, action: Callable[[], CheckResult]) -> CheckResult:
    try:
        return action()
    except (OSError, TimeoutError, ValueError) as error:
        return CheckResult(name, False, f"request failed: {error}")


def _identity_check(
    transport: SmokeTransport,
    expected_version: str,
) -> CheckResult:
    response = transport.get("/health")
    if response.status_code != 200:
        return CheckResult(
            "identity",
            False,
            f"GET /health returned HTTP {response.status_code}, expected 200.",
        )
    health = _as_object(response.payload, "identity")
    version = health.get("model_version")
    verdict = health.get("gate_verdict")
    if version != expected_version or verdict != "GO":
        return CheckResult(
            "identity",
            False,
            f"expected version={expected_version!r} and gate=GO; "
            f"got version={version!r}, gate={verdict!r}.",
        )
    return CheckResult(
        "identity",
        True,
        f"version={version!r}, gate={verdict!r}.",
    )


def _contract_check(transport: SmokeTransport) -> CheckResult:
    forbidden_record = dict(BEHAVIOR_RECORDS[0][1])
    forbidden_record["MonthlyCharges"] = 501.0
    response = transport.post("/predict", forbidden_record)
    if response.status_code != 422:
        return CheckResult(
            "contract",
            False,
            f"forbidden MonthlyCharges=501.0 returned HTTP "
            f"{response.status_code}, expected 422.",
        )
    response_text = json.dumps(response.payload, sort_keys=True)
    if "MonthlyCharges" not in response_text:
        return CheckResult(
            "contract",
            False,
            "HTTP 422 did not identify the forbidden MonthlyCharges field.",
        )
    return CheckResult(
        "contract",
        True,
        "forbidden MonthlyCharges=501.0 returned HTTP 422.",
    )


def _behavior_check(
    transport: SmokeTransport,
    expected_version: str,
    name: str,
    record: dict[str, object],
    expected_prediction: str,
) -> CheckResult:
    check_name = f"behavior:{name}"
    response = transport.post("/predict", record)
    if response.status_code != 200:
        return CheckResult(
            check_name,
            False,
            f"POST /predict returned HTTP {response.status_code}, expected 200.",
        )
    prediction = _as_object(response.payload, check_name)
    actual_prediction = prediction.get("prediction")
    actual_version = prediction.get("model_version")
    if actual_prediction != expected_prediction or actual_version != expected_version:
        return CheckResult(
            check_name,
            False,
            f"expected prediction={expected_prediction!r}, "
            f"version={expected_version!r}; got prediction={actual_prediction!r}, "
            f"version={actual_version!r}.",
        )
    return CheckResult(
        check_name,
        True,
        f"prediction={actual_prediction!r}, version={actual_version!r}.",
    )


def run_smoke_checks(
    transport: SmokeTransport,
    expected_version: str,
) -> list[CheckResult]:
    """Run identity, input-contract, and fixed behavior checks against a service."""
    if not expected_version.strip():
        raise ValueError("Expected model version must not be empty.")
    checks = [
        _run_check(
            "identity",
            lambda: _identity_check(transport, expected_version),
        ),
        _run_check("contract", lambda: _contract_check(transport)),
    ]
    checks.extend(
        _run_check(
            f"behavior:{name}",
            lambda name=name, record=record, expected=expected: _behavior_check(
                transport,
                expected_version,
                name,
                record,
                expected,
            ),
        )
        for name, record, expected in BEHAVIOR_RECORDS
    )
    return checks


def _store_version_paths(store_root: Path, version: str) -> tuple[Path, Path]:
    resolved_root = store_root.resolve()
    version_directory = (resolved_root / version).resolve()
    if version_directory.parent != resolved_root:
        raise ValueError(f"Invalid model store version: {version!r}")
    model_path = version_directory / "model.pkl"
    provenance_path = version_directory / "provenance.json"
    for required_path in (model_path, provenance_path):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Model store version {version!r} is missing {required_path.name}: "
                f"{required_path}"
            )
    return model_path, provenance_path


def _print_results(results: list[CheckResult]) -> int:
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{result.name}: {status} - {result.detail}")
    failed_count = sum(not result.passed for result in results)
    if failed_count:
        print(f"Smoke test FAILED: {failed_count}/{len(results)} checks failed.")
        return 1
    print(f"Smoke test passed: {len(results)} checks passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-test an in-process model-store version or deployed API."
    )
    parser.add_argument("--version", required=True, help="Expected model version.")
    parser.add_argument(
        "--store-root",
        type=Path,
        default=PROJECT_ROOT / "model-store",
        help="Model store directory for the in-process mode.",
    )
    parser.add_argument(
        "--url",
        help="Deployed service base URL; omit to test the store version in-process.",
    )
    parser.add_argument(
        "--host",
        help="Optional HTTP Host header for Knative/KServe ingress routing.",
    )
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero.")

    if args.url is not None:
        transport: SmokeTransport = EndpointTransport(
            args.url,
            args.timeout,
            host_header=args.host,
        )
        return _print_results(run_smoke_checks(transport, args.version))

    model_path, _ = _store_version_paths(args.store_root, args.version)
    from fastapi.testclient import TestClient

    app = create_app(model_path=model_path, model_version=args.version)
    with TestClient(app) as client:
        results = run_smoke_checks(TestClientTransport(client), args.version)
    return _print_results(results)


if __name__ == "__main__":
    raise SystemExit(main())
