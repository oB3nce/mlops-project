# HW4 — Serving

## R1 — Prediction API

`src/mlops_project/api.py` serves one Telco customer at `POST /predict` and
reports readiness and model identity at `GET /health`. The Pydantic request
fields are checked against `ModelInputSchema` by a focused test. Pandera
validates every typed request before inference; a contract failure returns
HTTP 422 with the failing field and check. Prediction responses include the
churn probability for the positive (`Yes`) class for rollout smoke checks.

At startup the API loads `models/model.pkl`, `models/run_id.txt`, and
`reports/gate.json`. It is ready only when all three files exist and the gate
report's run ID matches the model run ID. Otherwise `/health` returns 503.
`MODEL_PATH` can select another model artifact, and `MODEL_VERSION` supplies
the version returned by the API (defaults to `candidate`).

Run the Docker-free API tests:

```powershell
uv run pytest tests/test_api.py -v
```

Run the service after the model artifacts and matching gate report are
available:

```powershell
$env:MODEL_VERSION = "candidate"
uv run uvicorn mlops_project.api:app --host 127.0.0.1 --port 8000
```

The tests use temporary model and provenance files, so they do not need the
Compose stack, MLflow, or a Kubernetes cluster.

## R2 — Serving image

`Dockerfile` packages the API with `models/model.pkl`, its `models/run_id.txt`,
and `reports/gate.json`. The `image` target in `Makefile` checks that the
recorded verdict is `GO` for the exact run that produced the model before
calling `docker build`. A missing model, missing verdict, non-GO result, or
stale verdict stops the target with a reason; the Docker build is not started.

Build the image after training and gating:

```powershell
make image
```

Set the tag or model version when needed:

```powershell
make image IMAGE=mlops-project-api:hw4 MODEL_VERSION=hw4
```

The current workspace's `models/run_id.txt` and `reports/gate.json` must refer
to the same run. A `GO` verdict for an older run is intentionally rejected.

The image target verifies the current model and gate run IDs before invoking
Docker. For the current candidate, both identify run
`cd3af23ad99240ff9319b837a275da82`, and the verdict is `GO`. The
`make image MODEL_VERSION=v2` build completed successfully.

## R3 — Model versions and rollout plan

The file-based model store contains two independently published, gated
versions. Each version directory contains `model.pkl` and `provenance.json`,
which records its run ID and gate verdict. `model-publish` refuses a stale
gate or a non-GO verdict unless `FORCE=1` is explicitly supplied; it will not
overwrite an existing version.

| Version | MLflow run ID | Gate | Accuracy | F1 |
| --- | --- | --- | ---: | ---: |
| `v1` | `27f4fc550e844996bd8a67bde88ab6db` | GO | 0.8020 | 0.7939 |
| `v2` | `cd3af23ad99240ff9319b837a275da82` | GO | 0.8077 | 0.7996 |

`v2` was trained with `train.random_state: 43` while keeping the data split
unchanged at `prepare.random_state: 42`. The pipeline gate passed all
acceptance checks. Publish and inspect versions with:

```powershell
make model-publish VERSION=v1
make model-publish VERSION=v2
make store-list
make release-check
```

`release.yaml` defines a 10% canary replacing `v1` with `v2`, with smoke,
load, promotion, and rollback criteria. `make release-check` succeeds:
`v1 -> v2 at 10% canary`.

Verification after publishing: `uv run pytest -v` passes all 50 tests.

## R4 — Release smoke test

`src/mlops_project/smoke.py` runs four checks: the health endpoint reports the
expected model version and `GO` verdict; a customer with `MonthlyCharges=501`
is rejected with HTTP 422; and two fixed records return their expected churn
classes. A failing check makes the command exit non-zero.

The behavior fixtures come from the ends of `data/raw/dataset.csv`: its
second record (row index 1) is labeled `No`, and the second-to-last record
(row index 7041) is labeled `Yes`. Both published GO models return those
labels. For the first record, the `Yes` probabilities are 0.0308 (`v1`) and
0.0280 (`v2`); for the second they are 0.7487 (`v1`) and 0.7241 (`v2`).
These examples have substantial margin from the 0.5 decision boundary and
consistent predictions across both accepted versions, so they are useful
regression anchors rather than borderline cases.

Run against the selected store version in-process, or against a deployed API:

```powershell
make smoke VERSION=v2
make smoke-endpoint VERSION=v2 URL=http://127.0.0.1:8000
```

`tests/test_serving_smoke.py` creates a candidate with a `NO-GO` verdict
produced by the project's gate evaluator, runs the smoke CLI, and verifies
that it exits with status 1 and reports the failed identity check while the
contract and behavior checks pass.

Verification: both `make smoke VERSION=v2` and `make smoke-endpoint
VERSION=v2 URL=http://127.0.0.1:8765` passed all four checks; the latter was
run against a locally started Uvicorn service. The full suite passes all 51
tests.
