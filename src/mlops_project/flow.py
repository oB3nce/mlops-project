from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Prefect reads environment-backed settings during import.
load_dotenv(PROJECT_ROOT / ".env")

from prefect import flow, task
from prefect.client.orchestration import get_client
from prefect.client.schemas import TaskRun
from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterId
from prefect.client.schemas.objects import FlowRun
from prefect.flows import Flow
from prefect.states import State
from prefect.tasks import Task, exponential_backoff

from .evaluate import evaluate
from .gate import run_gate
from .prepare import prepare
from .train import load_training_config, train
from .validate import validate_dataset


FAILURE_LOG_PATH = PROJECT_ROOT / "reports" / "flow_failures.jsonl"
PIPELINE_TASK_NAMES = (
    "configuration-provenance",
    "validate",
    "prepare",
    "mlflow-health-check",
    "train",
    "evaluate",
    "gate",
)


def _pipeline_task_name(run_name: str) -> str:
    return next(
        (
            name
            for name in PIPELINE_TASK_NAMES
            if run_name == name or run_name.startswith(f"{name}-")
        ),
        run_name,
    )


def record_flow_failure(
    flow: Flow[Any, Any],
    flow_run: FlowRun,
    state: State,
) -> None:
    with get_client(sync_client=True) as client:
        task_runs = client.read_task_runs(
            flow_run_filter=FlowRunFilter(
                id=FlowRunFilterId(any_=[flow_run.id]),
            )
        )

    tasks = [
        {
            "task": _pipeline_task_name(task_run.name),
            "state": task_run.state_name,
            "started_at": (
                task_run.start_time.isoformat() if task_run.start_time else None
            ),
        }
        for task_run in sorted(
            task_runs,
            key=lambda task_run: task_run.start_time or task_run.created,
        )
    ]
    started_tasks = {task["task"] for task in tasks}
    record = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "flow": flow.name,
        "flow_run_id": str(flow_run.id),
        "flow_run_name": flow_run.name,
        "deployment_id": (
            str(flow_run.deployment_id) if flow_run.deployment_id else None
        ),
        "state": state.name,
        "failure": state.message or state.name,
        "tasks": tasks,
        "not_started": [
            name for name in PIPELINE_TASK_NAMES if name not in started_tasks
        ],
    }
    FAILURE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FAILURE_LOG_PATH.open("a", encoding="utf-8") as failure_log:
        failure_log.write(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        )


def _retry_mlflow_health_check(
    task: Task[Any, Any],
    task_run: TaskRun,
    state: State,
) -> bool:
    try:
        state.result()
    except urllib.error.HTTPError as error:
        return 500 <= error.code < 600
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return True
    return False


@task(name="validate")
def validate_task() -> dict[str, object]:
    return validate_dataset()


@task(name="configuration-provenance")
def configuration_provenance_task(
    require_committed_config: bool,
) -> dict[str, Any]:
    train_params, provenance = load_training_config()
    if (
        require_committed_config
        and provenance["params_yaml_git_status"] != "committed"
    ):
        raise RuntimeError(
            "Scheduled training requires a committed params.yaml. "
            'Run `git add params.yaml` and `git commit -m "Update training parameters"`, '
            "then rerun the schedule."
        )
    return {"train_params": train_params, "provenance": provenance}


@task(name="prepare")
def prepare_task() -> tuple[Path, Path, Path]:
    return prepare()


@task(
    name="mlflow-health-check",
    retries=3,
    retry_delay_seconds=exponential_backoff(backoff_factor=2),
    retry_jitter_factor=0.5,
    retry_condition_fn=_retry_mlflow_health_check,
)
def check_mlflow_task() -> str:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5500")
    health_url = f"{tracking_uri.rstrip('/')}/health"
    with urllib.request.urlopen(health_url, timeout=5):
        return health_url


@task(name="train")
def train_task(
    train_params: dict[str, Any],
    config_provenance: dict[str, str],
) -> str:
    return train(train_params, config_provenance)


@task(name="evaluate")
def evaluate_task() -> dict[str, Any]:
    return evaluate()


@task(name="gate")
def gate_task() -> dict[str, Any]:
    return run_gate()


@flow(
    name="telco-churn-training-pipeline",
    on_failure=[record_flow_failure],
)
def training_pipeline(require_committed_config: bool = False) -> dict[str, Any]:
    config = configuration_provenance_task(require_committed_config)
    validate_task()
    prepare_task()
    check_mlflow_task()
    train_task(config["train_params"], config["provenance"])
    evaluate_task()
    return gate_task()


def main() -> None:
    import argparse

    load_dotenv(PROJECT_ROOT / ".env")
    os.environ["PYTHONUTF8"] = "1"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--scheduled",
        action="store_true",
        help="run once, refusing to train unless params.yaml is committed",
    )
    run_mode.add_argument(
        "--serve",
        action="store_true",
        help="create and serve the cron deployment",
    )
    arguments = parser.parse_args()
    if arguments.serve:
        training_pipeline.serve(
            name="telco-churn-cron",
            cron=os.getenv("PREFECT_CRON", "0 9 * * *"),
            parameters={"require_committed_config": True},
            tags=["scheduled"],
            description="Scheduled Telco churn training with committed params.",
        )
    else:
        training_pipeline(require_committed_config=arguments.scheduled)


if __name__ == "__main__":
    main()
