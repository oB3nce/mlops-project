from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from prefect import flow, task
from prefect.client.schemas import TaskRun
from prefect.states import State
from prefect.tasks import Task, exponential_backoff

from .evaluate import evaluate
from .gate import run_gate
from .prepare import prepare
from .train import load_training_config, train
from .validate import validate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


@flow(name="telco-churn-training-pipeline")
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scheduled",
        action="store_true",
        help="refuse to train unless params.yaml is committed",
    )
    arguments = parser.parse_args()
    training_pipeline(require_committed_config=arguments.scheduled)


if __name__ == "__main__":
    main()
