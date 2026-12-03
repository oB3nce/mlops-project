from __future__ import annotations

import json
import os
import pickle
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pandera.errors import SchemaErrors
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .drift_metrics import DriftMetricsCollector
from .schemas import ModelInputSchema


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWN_HTTP_METHODS = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
)
KNOWN_ROUTE_TEMPLATES = frozenset({"/predict", "/health", "/metrics"})
KNOWN_STATUS_CODES = frozenset({"200", "404", "405", "422", "500", "503"})
REQUEST_LATENCY_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
)
_JSONL_LOCK = Lock()


def _append_jsonl(path: Path | None, record: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with _JSONL_LOCK, path.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, separators=(",", ":")) + "\n")


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class RequestMetricsMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        request_counter: Counter,
        request_duration: Histogram,
        request_log_path: Path | None,
    ) -> None:
        self.app = app
        self.request_counter = request_counter
        self.request_duration = request_duration
        self.request_log_path = request_log_path

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        started_at = time.perf_counter()
        recorded = False

        def record(status_code: int) -> None:
            nonlocal recorded
            if recorded:
                return
            recorded = True

            method = scope.get("method", "OTHER")
            if method not in KNOWN_HTTP_METHODS:
                method = "OTHER"

            route = getattr(scope.get("route"), "path", None)
            if route not in KNOWN_ROUTE_TEMPLATES:
                route = "unmatched"

            status_label = str(status_code)
            if status_label not in KNOWN_STATUS_CODES:
                status_label = "OTHER"

            self.request_counter.labels(
                method=method,
                route=route,
                status_code=status_label,
            ).inc()
            self.request_duration.labels(method=method, route=route).observe(
                time.perf_counter() - started_at
            )
            _append_jsonl(
                self.request_log_path,
                {
                    "timestamp": _utc_timestamp(),
                    "request_id": request_id,
                    "method": method,
                    "route": route,
                    "status_code": status_code,
                },
            )

        async def send_with_metrics(message: Message) -> None:
            if message["type"] == "http.response.start":
                record(message["status"])
                response_message = dict(message)
                response_message["headers"] = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"x-request-id"
                ] + [(b"x-request-id", request_id.encode("ascii"))]
                await send(response_message)
                return
            await send(message)

        try:
            await self.app(scope, receive, send_with_metrics)
        except Exception:
            record(500)
            raise


class PredictionRequest(BaseModel):
    """One Telco customer, with fields matching ``ModelInputSchema``."""

    model_config = ConfigDict(extra="forbid")

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float | None


class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    run_id: str
    gate_verdict: str


def create_app(
    *,
    model_path: Path | None = None,
    run_id_path: Path | None = None,
    gate_path: Path | None = None,
    model_version: str | None = None,
    request_log_path: Path | None = None,
    prediction_log_path: Path | None = None,
    drift_report_path: Path | None = None,
) -> FastAPI:
    """Create the API and load a gated model when its local artifacts are present."""
    configured_model_path = os.getenv("MODEL_PATH")
    model_path = model_path or (
        Path(configured_model_path)
        if configured_model_path
        else PROJECT_ROOT / "models" / "model.pkl"
    )
    run_id_path = run_id_path or PROJECT_ROOT / "models" / "run_id.txt"
    gate_path = gate_path or PROJECT_ROOT / "reports" / "gate.json"
    selected_version = (
        model_version
        if model_version is not None
        else os.getenv("MODEL_VERSION", "candidate")
    )
    if not selected_version.strip():
        raise ValueError("MODEL_VERSION must not be empty.")

    request_log_path = request_log_path or (
        Path(os.environ["REQUEST_LOG_PATH"])
        if os.getenv("REQUEST_LOG_PATH")
        else None
    )
    prediction_logging_enabled = os.getenv(
        "PREDICTION_LOG_ENABLED", "false"
    ).strip().lower() in {"1", "true", "yes"}
    prediction_log_path = prediction_log_path or (
        Path(os.environ["PREDICTION_LOG_PATH"])
        if prediction_logging_enabled and os.getenv("PREDICTION_LOG_PATH")
        else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.model_metadata = None

        provenance_path = model_path.parent / "provenance.json"
        missing_paths = [
            path
            for path in (
                (model_path, provenance_path)
                if provenance_path.is_file()
                else (model_path, run_id_path, gate_path)
            )
            if not path.is_file()
        ]
        if missing_paths:
            app.state.load_error = (
                "model not loaded; required artifact(s) not found: "
                + ", ".join(str(path) for path in missing_paths)
            )
        else:
            with model_path.open("rb") as model_file:
                model = pickle.load(model_file)
            if provenance_path.is_file():
                with provenance_path.open(encoding="utf-8") as provenance_file:
                    provenance = json.load(provenance_file)
                if not isinstance(provenance, dict):
                    raise ValueError(
                        f"Model provenance must be a JSON object: {provenance_path}"
                    )
                run_id = provenance.get("run_id")
                verdict = provenance.get("gate_verdict")
                version = provenance.get("store_version", selected_version)
                if not isinstance(run_id, str) or not run_id.strip():
                    raise ValueError(f"Model provenance has no run ID: {provenance_path}")
                if not isinstance(verdict, str) or not verdict.strip():
                    raise ValueError(
                        f"Model provenance has no gate verdict: {provenance_path}"
                    )
                if not isinstance(version, str) or not version.strip():
                    raise ValueError(
                        f"Model provenance has no store version: {provenance_path}"
                    )
                app.state.model = model
                app.state.model_metadata = {
                    "model_version": version,
                    "run_id": run_id,
                    "gate_verdict": verdict,
                }
                app.state.load_error = None
            else:
                run_id = run_id_path.read_text(encoding="utf-8").strip()
                with gate_path.open(encoding="utf-8") as gate_file:
                    gate = json.load(gate_file)

                if not run_id:
                    raise ValueError(f"Model run ID file is empty: {run_id_path}")
                if not isinstance(gate, dict):
                    raise ValueError(f"Gate report must be a JSON object: {gate_path}")
                if gate.get("run_id") != run_id:
                    app.state.load_error = (
                        "model not loaded; gate report run ID does not match "
                        f"the model run ID in {run_id_path}"
                    )
                else:
                    verdict = gate.get("verdict")
                    if not isinstance(verdict, str) or not verdict.strip():
                        raise ValueError(
                            f"Gate report has no verdict for model run {run_id!r}: {gate_path}"
                        )
                    app.state.model = model
                    app.state.model_metadata = {
                        "model_version": selected_version,
                        "run_id": run_id,
                        "gate_verdict": verdict,
                    }
                    app.state.load_error = None
        yield

    app = FastAPI(
        title="Telco churn prediction",
        version="1.0.0",
        lifespan=lifespan,
    )
    metrics_registry = CollectorRegistry()
    request_counter = Counter(
        "http_requests",
        "HTTP requests served by the prediction API.",
        labelnames=("method", "route", "status_code"),
        registry=metrics_registry,
    )
    request_duration = Histogram(
        "http_request_duration_seconds",
        "HTTP request duration in seconds.",
        labelnames=("method", "route"),
        buckets=REQUEST_LATENCY_BUCKETS,
        registry=metrics_registry,
    )
    metrics_registry.register(
        DriftMetricsCollector(
            drift_report_path or PROJECT_ROOT / "reports" / "drift.json"
        )
    )
    app.add_middleware(
        RequestMetricsMiddleware,
        request_counter=request_counter,
        request_duration=request_duration,
        request_log_path=request_log_path,
    )
    app.state.prediction_log_path = prediction_log_path

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(
            generate_latest(metrics_registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        if app.state.model is None:
            raise HTTPException(status_code=503, detail=app.state.load_error)
        return HealthResponse(status="ok", **app.state.model_metadata)

    @app.post("/predict", response_model=PredictionResponse)
    def predict(
        request: PredictionRequest,
        http_request: Request,
    ) -> PredictionResponse:
        payload = request.model_dump()
        try:
            features = ModelInputSchema.validate(
                pd.DataFrame([payload]),
                lazy=True,
            )
        except SchemaErrors as error:
            failures = [
                {
                    "field": str(failure["column"]),
                    "check": str(failure["check"]),
                    "value": str(failure["failure_case"]),
                }
                for failure in error.failure_cases.to_dict(orient="records")
            ]
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "payload failed the model-input contract",
                    "failures": failures,
                },
            ) from error

        if app.state.model is None:
            raise HTTPException(status_code=503, detail=app.state.load_error)

        prediction = app.state.model.predict(features)[0]
        positive_class_index = list(app.state.model.classes_).index("Yes")
        probability = float(
            app.state.model.predict_proba(features)[0][positive_class_index]
        )
        result = PredictionResponse(
            prediction=str(prediction),
            probability=round(probability, 4),
            model_version=app.state.model_metadata["model_version"],
        )
        cohort = http_request.headers.get("x-monitor-cohort")
        prediction_record: dict[str, object] = {
            "timestamp": _utc_timestamp(),
            "request_id": http_request.state.request_id,
            "route": "/predict",
            "inputs": payload,
            "prediction": result.prediction,
            "probability": result.probability,
            "model_version": result.model_version,
        }
        if cohort in {"reference", "drifted"}:
            prediction_record["cohort"] = cohort
        _append_jsonl(app.state.prediction_log_path, prediction_record)
        return result

    return app


app = create_app()
