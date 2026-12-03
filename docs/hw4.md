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
`reports/gate.json`, and the two published versions. Before `docker build`,
`make image` prepares the two release versions and verifies a `GO` verdict for
the exact current model run. An incomplete store or non-GO/stale verdict stops
the image build with a reason.

From a fresh clone, install the locked dependencies and run the release
preparation. If `data/raw/dataset.csv` is absent, it restores the file from the
byte-verified, committed v2 CSV fallback and checks it against the DVC pointer.
It trains and gates v1 (seed 42) and v2 (seed 43) with a local SQLite MLflow
store, publishes both versions, and leaves v2 as the current image candidate.
No Compose stack or cluster is needed:

```powershell
uv sync --frozen --all-groups
make release-models
make image
```

`make image` depends on `release-models`, so it also prepares missing artifacts
when run by itself. Both targets refuse an incomplete or non-GO release; image
build only starts after the current model run ID matches the GO gate report.
The model binaries and provenance are generated under `model-store/` and
ignored by Git; rerun `make release-models` to reconstruct them from source.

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
overwrite an existing version. Model
artifacts are intentionally not committed; `make release-models` creates both
from the pinned dataset and the checked-in pipeline parameters.

| Version | MLflow run ID | Gate | Accuracy | F1 |
| --- | --- | --- | ---: | ---: |
| `v1` | `27f4fc550e844996bd8a67bde88ab6db` | GO | 0.8020 | 0.7939 |
| `v2` | `cd3af23ad99240ff9319b837a275da82` | GO | 0.8077 | 0.7996 |

`v2` was trained with `train.random_state: 43` while keeping the data split
unchanged at `prepare.random_state: 42`. The pipeline gate passed all
acceptance checks. Publish and inspect versions with:

```powershell
make release-models
make store-list
make release-check
```

`release.yaml` defines a 10% canary replacing `v1` with `v2`, with smoke,
load, promotion, and rollback criteria. `make release-check` succeeds:
`v1 -> v2 at 10% canary`.

Verification: `uv run pytest -q` passes 77 tests.

Recorded command output:

```text
make store-list
v1: gate=GO run_id=27f4fc550e844996bd8a67bde88ab6db model=yes
v2: gate=GO run_id=cd3af23ad99240ff9319b837a275da82 model=yes

make release-check
Release plan valid: v1 -> v2 at 10% canary.
```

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

Verification: both `make smoke VERSION=v2` and
`make smoke-endpoint VERSION=v2 URL=http://127.0.0.1:8765` passed all four
checks; the latter was run against a locally started Uvicorn service. The
final `uv run pytest -q` suite passes 77 tests.

Recorded in-process output:

```text
make smoke VERSION=v2
identity: PASS - version='v2', gate='GO'.
contract: PASS - forbidden MonthlyCharges=501.0 returned HTTP 422.
behavior:head-no: PASS - prediction='No', version='v2'.
behavior:tail-yes: PASS - prediction='Yes', version='v2'.
Smoke test passed: 4 checks passed.
```

## R5 — KServe canary and rollback

The rollout was run on the local `kind-hw4-kserve` cluster with KServe
`v0.15.0`, Knative Serving and net-istio `v1.17.0`, Istio `1.24.2`, and
cert-manager `v1.17.2`. The serving image contains both published store
versions; the InferenceService selects one with `MODEL_PATH`, so v1 and v2
use the same image. Knative's local tag resolution was configured for
`kind.local`, and image pulls are disabled for the locally loaded image.

The manifests are [k8s/inferenceservice.yaml](../k8s/inferenceservice.yaml)
and [k8s/inferenceservice-canary.yaml](../k8s/inferenceservice-canary.yaml).
The second manifest changes the model path to v2 and starts its canary at 0%.
The make targets below apply these manifests, wait for readiness, smoke-test
the tagged candidate route before shifting traffic, measure requests from a
temporary in-cluster pod, and patch the canary percentage for rollback.

### 1. Deploy v1

Command:

```text
make isvc-deploy
```

Output:

```text
kubectl apply -f k8s/inferenceservice.yaml
inferenceservice.serving.kserve.io/telco-churn configured
uv run python -m mlops_project.kserve_rollout wait-ready
InferenceService ready: http://telco-churn.default.svc.cluster.local
NAME          URL                                            READY   PREV   LATEST   PREVROLLEDOUTREVISION   LATESTREADYREVISION           AGE
telco-churn   http://telco-churn.default.svc.cluster.local   True           100                              telco-churn-predictor-00002   20m
v1: 100% revision=telco-churn-predictor-00002 tag=latest
```

The initial attempt used an unqualified local Docker image name, which
Knative tried to resolve on Docker Hub. After loading the `kind.local` image
and configuring Knative to skip tag resolution for that local name, the
InferenceService became Ready on revision `telco-churn-predictor-00002`.

### 2. Deploy v2 at 0%, smoke it, then shift

Command and output for applying v2 at 0%:

```text
make isvc-canary
kubectl apply -f k8s/inferenceservice-canary.yaml
inferenceservice.serving.kserve.io/telco-churn configured
uv run python -m mlops_project.kserve_rollout wait-ready
InferenceService ready: http://telco-churn.default.svc.cluster.local
NAME          URL                                            READY   PREV   LATEST   PREVROLLEDOUTREVISION         LATESTREADYREVISION           AGE
telco-churn   http://telco-churn.default.svc.cluster.local   True    100    0        telco-churn-predictor-00002   telco-churn-predictor-00003   21m
v2: 0% revision=telco-churn-predictor-00003 tag=latest
v1: 100% revision=telco-churn-predictor-00002 tag=prev
```

`make canary-shift` smoke-tested the `latest` tagged route for v2 while it
was still at 0%. All checks passed before the command assigned the 10% from
`release.yaml`:

```text
make canary-shift
identity: PASS - version='v2', gate='GO'.
contract: PASS - forbidden MonthlyCharges=501.0 returned HTTP 422.
behavior:head-no: PASS - prediction='No', version='v2'.
behavior:tail-yes: PASS - prediction='Yes', version='v2'.
Canary smoke passed for v2 at http://latest-telco-churn-predictor.default.svc.cluster.local.
Canary traffic shifted to v2 at 10%.
v2: 10% revision=telco-churn-predictor-00003
v1: 90% revision=telco-churn-predictor-00002
```

### 3. Count traffic from inside the cluster

`make split-measure` starts a temporary pod in the cluster and sends 200
requests to the InferenceService predictor address. At the configured 10%
canary, the observed counts were:

```text
make split-measure N=200
Requests sent inside cluster: 200
model version v1: 181 requests
model version v2: 19 requests
prediction counts: {"No": 100, "Yes": 100}
pod "hw4-split-measure-1796291605" deleted from default namespace
```

The 19 v2 responses are the canary answers already served; the two tagged
smoke records returned `No` and `Yes` respectively.

### 4. Run and time the rollback

The rollback command set the canary percentage to 0 and waited for routing
status to confirm v1 at 100%. The same run sent another 200 requests after
the rollback and checked `/health`:

```text
make rollback
Rollback completed in 2.90 seconds.
v2: 0% revision=telco-churn-predictor-00003
v1: 100% revision=telco-churn-predictor-00002

make isvc-status
NAME          URL                                            READY   PREV   LATEST   PREVROLLEDOUTREVISION         LATESTREADYREVISION           AGE
telco-churn   http://telco-churn.default.svc.cluster.local   True    100    0        telco-churn-predictor-00002   telco-churn-predictor-00003   24m
v2: 0% revision=telco-churn-predictor-00003 tag=latest
v1: 100% revision=telco-churn-predictor-00002 tag=prev

make split-measure N=200
Requests sent inside cluster: 200
model version v1: 200 requests
prediction counts: {"No": 100, "Yes": 100}
pod "hw4-split-measure-1796291627" deleted from default namespace

make isvc-health
{
  "gate_verdict": "GO",
  "model_version": "v1",
  "run_id": "27f4fc550e844996bd8a67bde88ab6db",
  "status": "ok"
}
```

### 5. Rollback boundaries

Rollback changes KServe traffic routing; it does not undo predictions already
served by v2, change the MLflow registry, restore baseline metrics, or reset
DVC inputs/configuration.

```text
MLflow registered models: []
telco-churn-model present: False
champion alias: absent (registered model does not exist)

metrics/baseline.json:
  accuracy: 0.802
  f1: 0.7939
  precision: 0.792
  recall: 0.802
  source alias/model/version/run: champion / telco-churn-model / 2 / 3c2af3aeb423436eb64482c4ffc70c59

uv run dvc status
Data and pipelines are up to date.
data/raw/dataset.csv.dvc md5: 0f9de68e012bd3aed5fa7cdc9fc421af
params.yaml train.random_state: 43; prepare.random_state: 42
```

The registry had no registered models before rollout and still has none, so
there was no live `champion` alias to restore. The baseline file still
contains the older champion's metrics and source metadata shown above. DVC
remains up to date with the same dataset pointer and model-training
configuration; traffic rollback did not change those files.

## R6 — Request metrics

The API exposes Prometheus text-format metrics at `GET /metrics`. A request
counter records method, route template, and status code. To keep label
cardinality bounded, methods are limited to `GET`, `POST`, `PUT`, `PATCH`,
`DELETE`, `HEAD`, `OPTIONS`, and `OTHER`; routes are `/predict`, `/health`,
`/metrics`, or `unmatched`; statuses are `200`, `404`, `405`, `422`, `500`,
`503`, or `OTHER`. Arbitrary paths and unsupported label values are never
copied into a metric label.

The `http_request_duration_seconds` histogram records method and route, with
buckets at 5, 10, 25, 50, 100, 250, and 500 milliseconds, then 1, 2.5, and
5 seconds (plus Prometheus's implicit `+Inf` bucket). Each API app owns an
isolated registry. The test sends requests to two distinct nonexistent
paths and confirms both 404s produce one `unmatched` counter series with a
count of 2, without either raw path appearing in `/metrics`.

Verification:

```text
uv run pytest tests/test_api.py -v
10 passed

uv run pytest -v
77 passed
```

Live `/metrics` excerpt after the traffic replay:

```text
http_requests_total{method="POST",route="/predict",status_code="200"} 1781.0
http_requests_total{method="POST",route="/predict",status_code="422"} 21.0
http_request_duration_seconds_count{method="POST",route="/predict"} 1802.0
```

## R7 — SLO and alert

[`slo.yaml`](../slo.yaml) targets 99.9% successful valid `POST /predict`
requests over 30 days. A 422 is excluded: it rejects a contract-invalid
client request, not a service failure. Error budget: `30 × 24 × 60 ×
(1 − 0.999) = 43.2 minutes`.

Compose runs the API as `api`; Prometheus scrapes `api:8000/metrics`.
`PredictionApiDown` fires when that target is down for 15 seconds. It pages
because the entire prediction endpoint is unavailable.

Verification: `docker compose stop api`; Prometheus API `/api/v1/alerts`
returned:

```text
alertname: PredictionApiDown
state: firing
severity: page
job: mlops-api
description: Prometheus cannot scrape the API at api:8000.
```

The API was restarted and returned HTTP 200 from `/health`; the Prometheus
target returned to `up`.

## R8 — Drift and degradation

The original [Evidently report](../reports/drift-report.html) compares 5,634
training rows with 1,409 held-out rows from DVC dataset MD5
`0f9de68e012bd3aed5fa7cdc9fc421af`. At threshold `0.05`, all 19 features
were below threshold: numeric Wasserstein scores were `tenure=0.0246`,
`MonthlyCharges=0.0293`, `TotalCharges=0.0441`; categorical/binary
Jensen-Shannon scores ranged from `0.0036` (`PaperlessBilling`) to `0.0235`
(`OnlineBackup`). Both windows passed the same input contract.

The extended [Lab 12 Evidently report](../reports/lab12-drift-report.html)
and [machine-readable report](../reports/lab12-drift-report.json) were
generated from the logged windows.

### Lab 12 evidence

The API writes one request-log row per request and a prediction-log row only
for successful `/predict` calls. In the 200-request 9:1 replay, 180 returned
200 and 20 returned 422; all 180 successful responses had matching request
IDs in the prediction log, and none of the 422s did. The monitor used
`MonthlyCharges` from the DVC-pinned training data as reference (5,634 rows);
the current windows were 800 logged, contract-valid predictions each.

| Replay / reference | PSI | Result |
| --- | ---: | --- |
| Known-good / pinned | 0.0243 | NO_DRIFT |
| Known-good / unfiltered (1,127 invalid reference rows) | 0.2867 | False alarm |
| Known-good / 50-row reference, seed 1 / 2 | 0.0992 / 0.1781 | Insufficient |
| Drifted / pinned | 0.2023 | DRIFT |
| Drifted / same prediction log as reference | 0.0000 | Hides shift |

Policy: PSI threshold `0.10`, minimum `300` rows. At 300 rows, good-window
PSI was `0.0250–0.0549` and drifted PSI `0.1681–0.2716`; at 800, they were
`0.0104–0.0291` and `0.1835–0.2023`. The K-S p-value fell from `0.1786`
at 50 rows to `6.10e-15` at 800; PSI moved from `0.2954` to `0.2023`.
`MonthlyCharges=501` violations were rejected, while the shifted, labeled
cohort passed the contract.

On the logged 800-row windows, weighted F1 was `0.8008` for known-good and
`0.7896` for drifted traffic (drop `0.0112`, policy minimum `0.0100`);
ROC-AUC was `0.8500` and `0.8237`. The report therefore returned
`DRIFT_AND_DEGRADATION` with `action=rollback`. `drift.yaml` maps this to
rollback; drift alone collects labels, and degradation alone prompts
investigation.

Recorded monitor output:

```text
make drift-report COHORT=drifted N=800 IMPACT=1
reference f1=0.8008 roc_auc=0.8500; drifted f1=0.7896 roc_auc=0.8237
f1 drop=0.0112; min_drop=0.0100; degradation=YES
cohort=drifted reference=pinned reference_n=5634 current_n=800 MonthlyCharges_PSI=0.2023 threshold=0.1000 min_samples=300 verdict=DRIFT
overall_verdict=DRIFT_AND_DEGRADATION; action=rollback
```

The API exports the latest report through `DriftMetricsCollector`; Prometheus
scrapes it at `api:8000/metrics`. Four drift alerts are configured as tickets:
input drift, insufficient window, stale report (24h), and no valid prediction
requests (1h). The separate `PredictionApiDown` alert remains a page because
the whole API is unavailable. With the drift report loaded, Prometheus
`/api/v1/alerts` showed `InputDriftDetected: firing`, `severity=ticket`;
the report-age and insufficient-window alerts were inactive.

Decision: roll back a model when drift and the F1 drop occur together, then
collect more labeled traffic before retraining. Drift alone is not enough to
justify a retrain. This replay includes held-out `Churn` labels, so its
accuracy is measurable; unlabeled live requests cannot be scored until their
outcomes arrive.

## R9 — Release and rollback command runbook

This runbook documents the tested `v1` → `v2` release. `make promote` re-runs
the v2 smoke test and only promotes when v2 is currently receiving the
configured 10% canary share. Before promotion, complete the `release.yaml`
checks with `make split-measure N=1000`: at least 1,000 canary requests, no
5xx, error rate below 1%, p95 below 500 ms, and smoke checks passing. The
measurement prints status counts, error rate, and p95, and fails on any
non-2xx response. The canary itself was smoke-tested and traffic-shifted;
promotion is intentionally not run here so the recorded post-rollback state
remains v1 at 100%.

Rollback was run: `make rollback` completed in 2.90 seconds; `make isvc-status`
showed v1 at 100% and v2 at 0%, and `make isvc-health` returned v1 with gate
`GO`. See the R5 command outputs above.

## HW4 command reference

Run from the repository root. Release preparation uses the committed,
checksum-verified data fallback and creates fresh gated artifacts without
Docker, Compose, or a cluster.

### R1–R4: test, build, publish, and smoke

```powershell
uv sync --frozen --all-groups
make release-models
make store-list
make release-check
make image
uv run pytest tests/test_api.py -v
uv run pytest tests/test_serving_smoke.py -v
uv run pytest -v
$env:MODEL_VERSION = "candidate"
uv run uvicorn mlops_project.api:app --host 127.0.0.1 --port 8000
make image IMAGE=mlops-project-api:hw4 MODEL_VERSION=hw4
make smoke VERSION=v1
make smoke VERSION=v2
make smoke-endpoint VERSION=v2 URL=http://127.0.0.1:8000
# After training and a GO gate, publish a new, unused version:
make model-publish VERSION=v3
```

### R5: deploy, canary, promote, and roll back

```powershell
make kserve-image
make isvc-deploy
make isvc-status
make isvc-health
make isvc-canary VERSION=v2
make canary-shift
make split-measure N=1000
make promote
make isvc-status
make isvc-health
make rollback
make isvc-status
make isvc-health
```

### R6–R8: metrics, alerts, and drift

```powershell
docker compose up -d --wait
docker compose restart prometheus
make predictions-on
make request
make request INVALID=1
make traffic N=200 MIX=valid=9,violation=1
make api-logs N=300
make predictions-head N=300
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/metrics
Invoke-RestMethod http://127.0.0.1:9090/api/v1/alerts
make api-down
Start-Sleep -Seconds 20
Invoke-RestMethod http://127.0.0.1:9090/api/v1/alerts
make api-up
make traffic N=800
make traffic-drift N=800 SEED=1
make drift-report COHORT=reference N=800
make drift-report COHORT=reference N=800 REFERENCE=unfiltered
make drift-report COHORT=reference N=800 REFERENCE=small SEED=1
make drift-report COHORT=reference N=800 REFERENCE=small SEED=2
make drift-sample-size
make drift-calibrate
make drift-policy
make drift-insufficient
make drift-impact N=800
make drift-report COHORT=drifted N=800 IMPACT=1
make drift-vs-contract
make drift-open
make test-drift
uv run dvc status
```
