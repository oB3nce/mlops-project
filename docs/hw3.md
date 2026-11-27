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
