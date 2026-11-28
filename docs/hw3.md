# HW3 — Prefect orchestration

## R1 — A flow over the training chain

The `telco-churn-training-pipeline` flow in
[`flow.py`](../src/mlops_project/flow.py) runs the existing DVC stage
functions in order, with an MLflow health check before training:
`configuration-provenance` → `validate` → `prepare` → `mlflow-health-check`
→ `train` → `evaluate` → `gate`.
A failure stops the flow at that task, so the Prefect UI shows which pipeline
step failed.

I kept the DVC stages as separate Prefect tasks rather than wrapping the whole
pipeline in one `dvc repro` task. This project already has callable stage
functions and DVC's cache remains useful when running DVC directly. In Prefect,
the separate tasks make the failure point and the successful steps before it
visible without hiding the chain inside a single DVC task. DVC's dependency
graph, cache, and reproducible command-line workflow are otherwise unchanged.

The Prefect server and the project client are both pinned to Prefect `3.4.25`.
The server stores run metadata in the `prefectdb` database on the existing
Postgres service; Postgres' named volume preserves that database across
container restarts. On the first initialization of that volume,
`scripts/10-create-prefect-db.sql` creates the database.

## R2 — Retry policy

Only the MLflow health-check task retries. Its HTTP `GET /health` request is
read-only, so repeating it is safe, and a refused connection, timeout, or
server-side 5xx can clear without changing the request. It makes three retries
after the initial attempt, with exponential delays of 2, 4, and 8 seconds and
50% jitter. HTTP 4xx responses and other errors are not retried.

| Task | Retries? | Reason |
| --- | --- | --- |
| `configuration-provenance` | No | Reading local parameters and Git status is deterministic; a dirty config needs a commit, not a retry. |
| `validate` | No | Invalid input or a schema violation will not be fixed by repeating local validation. |
| `prepare` | No | It is deterministic local processing; missing or invalid data needs correction, not another attempt. |
| `mlflow-health-check` | Yes — 3 retries | A read-only health request can recover from a temporary network outage or server 5xx; exponential backoff and jitter avoid hammering the service. |
| `train` | No | Training creates a new MLflow run; an automatic retry could leave a duplicate run or artifact upload if the first attempt partially succeeded. |
| `evaluate` | No | Evaluation writes local metric files and logs metric history to MLflow; repeating after a partial failure can append duplicate metric points. |
| `gate` | No | It reads local reports and writes a deterministic verdict; invalid metrics or acceptance settings will not improve on retry. |

The MLflow `train` operation is not idempotent: every invocation calls
`mlflow.start_run()` without a fixed run ID, creating a new run. I have not made
training retry-safe and therefore leave task retries disabled for it. If MLflow
fails after accepting some writes, blindly restarting training could create a
second run even though the first run already exists.

## R3 — Parameters in a commit

The model hyperparameters live in the committed `params.yaml`. The
`configuration-provenance` task snapshots the training parameters before the
other stages run. That snapshot is passed into `train`, so the values used are
the same values recorded in MLflow as run parameters. The run also has
`params_yaml_git_status`, `params_yaml_git_commit`, and `params_yaml_sha256`
tags. The status is `committed` only when `params.yaml` has neither staged nor
unstaged changes.

`training_pipeline` has a `require_committed_config` flow parameter. Manual runs
default to `False` and can use local parameter experiments; the provenance
tags then say `uncommitted`. Scheduled deployments must pass
`{"require_committed_config": true}`. The check is the first task and fails
before validation, preparation, or training if `params.yaml` is dirty. Its
error message tells the operator to stage and commit the file. The parameter
only controls the configuration guard; it does not alter model construction.

With the current committed `n_estimators: 201`, the equivalent manual and
scheduled commands are:

```powershell
# Manual entry point; accepts a dirty params.yaml and records its status.
uv run python -m mlops_project.flow

# Scheduled entry point; same flow, with the deployment's committed-config setting.
uv run python -m mlops_project.flow --scheduled
```

To demonstrate the policy in a fresh clone:

1. Change `train.n_estimators` in `params.yaml` from `201` to `202` without
   committing it, then run `uv run python -m mlops_project.flow`. The train
   task logs `n_estimators=202` and the run's `params_yaml_git_status` tag is
   `uncommitted`.
2. Run `uv run python -m mlops_project.flow --scheduled` with that same file.
   The first task fails with the commit instruction; `train` does not run.
3. Commit the changed parameter and rerun
   `uv run python -m mlops_project.flow --scheduled`. The run records
   `n_estimators=202` and `params_yaml_git_status=committed`.

If Git has no identity configured in the clone, configure a local identity
before step 3:

```powershell
git config user.name "Your Name"
git config user.email "you@example.com"
git add params.yaml
git commit -m "Update training parameters"
```

Copy `.env.example` to `.env`, then start the services and run the flow:

```powershell
docker compose up -d --wait
uv run python -m mlops_project.flow
```

The Prefect UI is at <http://localhost:4200>. The client URL in `.env` must end
in `/api`; the example uses `http://127.0.0.1:4200/api`.

The Postgres initialization script only runs when the data volume is first
created. If an existing volume predates the Prefect database, create `prefectdb`
once in that Postgres instance before starting the Prefect service (adjust the
user and database names if you changed the `.env` values):

```powershell
docker compose exec postgres psql -U mlflow -d mlflowdb -c "CREATE DATABASE prefectdb;"
```

## R4 — Cron deployment

Create the deployment and keep its runner alive with:

```powershell
uv run python -m mlops_project.flow --serve
```

This serves deployment `telco-churn-cron` with
`require_committed_config=true`. `PREFECT_CRON` defaults to `0 9 * * *`
(daily at 09:00 UTC); change it to the team's operational cadence as needed.
Keep this process running to execute scheduled runs. For the evidence below,
I temporarily set the cron to every minute, then restored the daily default.

Scheduled run evidence from Prefect history:

| Deployment | Run name | State | Start time |
| --- | --- | --- | --- |
| `telco-churn-cron` | `agate-locust` | Failed | 2026-11-27 13:55:00 UTC (14:55 CET) |

Prefect recorded this as `auto-scheduled` with `created_by=CronSchedule`.
It started and failed at the committed-config check because I temporarily
changed `n_estimators` to demonstrate R3; no model training ran. The parameter
was restored to the committed value afterward.

If the serving process stops, future runs may remain scheduled or stop being
created, but Prefect will not necessarily create a failed run for the missing
process. The team operating the deployment must monitor runner health and alert
when the latest run is overdue; they must restart the serving process.

## R5 — Failure reporting

The flow's `on_failure` hook appends a JSONL record to
`reports/flow_failures.jsonl`, including the error, task states and tasks not
started. To fail inside the flow, temporarily point the health check at an
unused port:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:65534"
uv run python -m mlops_project.flow
Remove-Item Env:MLFLOW_TRACKING_URI
```

Prefect recorded run `lilac-grebe` as `Failed`, started at `2026-11-27
14:16:07 UTC`. `configuration-provenance`, `validate` and `prepare` completed;
`mlflow-health-check` failed after retries; `train`, `evaluate` and `gate` did
not start. The log contains this excerpt (the OS error text is shortened):

```text
configuration-provenance-219: Completed
validate-322: Completed
prepare-b43: Completed
mlflow-health-check-530: retry 1/3, 2/3, 3/3; Failed (retries exhausted)
Flow run lilac-grebe: Failed
```

```json
{"flow_run_name":"lilac-grebe","state":"Failed","failure":"URLError: connection refused (WinError 10061)","tasks":[{"task":"configuration-provenance","state":"Completed"},{"task":"validate","state":"Completed"},{"task":"prepare","state":"Completed"},{"task":"mlflow-health-check","state":"Failed"}],"not_started":["train","evaluate","gate"]}
```

The Prefect tasks call the existing stage functions directly, not `dvc repro`,
so no DVC stages ran. The generated processed files and validation report were
restored; DVC pointers were unchanged.

## R6 — Quality gate

The flow ends at the gate; `NO-GO` raises an error and fails the flow.
Registration is a separate command, and it checks both a `GO` verdict and the
matching run ID before creating a version or changing an alias.

For the refusal demo, I temporarily set `train.n_estimators: 1` and
`train.max_depth: 1` in `params.yaml`, then ran the manual flow. Run
`amiable-hyena` failed at the gate (`2026-11-27 14:22:59 UTC`): verdict
`NO-GO`, accuracy `0.7346` (minimum `0.79`), F1 `0.6222` (minimum `0.78`).
Candidate run ID: `7b6556361ff143b684235a7b311aee93`. A registration attempt
with that ID was refused:

```powershell
uv run python -m mlops_project.register_model --run-id 7b6556361ff143b684235a7b311aee93
```

It returned `Cannot publish model: gate verdict is 'NO-GO'`. The registry was
unchanged before/after: versions 1 (`14be682bdffc443d8e9472a7632623a0`) and 2
(`3c2af3aeb423436eb64482c4ffc70c59`); aliases `staging` → 1 and `champion` →
2. I restored `params.yaml`, generated data/model files, metrics and reports;
no DVC pointer or lockfile was changed.

## R7 — Run history

Prefect history snapshot (2026-11-28): 14 flow runs — 6 `Failed`, 1
`Crashed`, 2 `Completed`, 3 `Scheduled`, 1 `Late` and 1 `Pending`. There were
47 task runs — 40 `Completed`, 6 `Failed` and 1 `Crashed`.

The `mlflow-health-check` task actually retried: runs `lilac-grebe` and
`muscular-dogfish` each show 4 attempts (initial attempt plus 3 retries).
Deployment `telco-churn-cron` uses cron `0 9 * * *` (daily at 09:00 UTC).

## What this orchestrator cannot tell you

Prefect records task states, but a successful task does not prove that the
dataset is representative or the model is useful beyond the metrics and slices
configured in `params.yaml`. It also does not monitor the `--serve` process.
If that process stops, a missing scheduled run may produce no failure record.
Finally, the failure JSONL is on the worker's local disk, so it is unavailable
if that machine or its workspace is lost.