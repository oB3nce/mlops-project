from __future__ import annotations

import json
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pandera.errors import SchemaErrors
from pydantic import BaseModel, ConfigDict

from .schemas import ModelInputSchema


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        if app.state.model is None:
            raise HTTPException(status_code=503, detail=app.state.load_error)
        return HealthResponse(status="ok", **app.state.model_metadata)

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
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
        return PredictionResponse(
            prediction=str(prediction),
            probability=round(probability, 4),
            model_version=app.state.model_metadata["model_version"],
        )

    return app


app = create_app()
