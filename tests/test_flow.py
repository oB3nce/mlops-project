import json
import urllib.error
from contextlib import nullcontext
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

from prefect import flow
from prefect.context import TaskRunContext
from prefect.testing.utilities import prefect_test_harness

from mlops_project import flow as pipeline


class _FailedState:
    def __init__(self, error):
        self.error = error

    def result(self):
        raise self.error


def test_training_flow_runs_stages_in_order(monkeypatch):
    calls = []
    assert [
        pipeline.configuration_provenance_task.name,
        pipeline.validate_task.name,
        pipeline.prepare_task.name,
        pipeline.check_mlflow_task.name,
        pipeline.train_task.name,
        pipeline.evaluate_task.name,
        pipeline.gate_task.name,
    ] == [
        "configuration-provenance",
        "validate",
        "prepare",
        "mlflow-health-check",
        "train",
        "evaluate",
        "gate",
    ]
    assert pipeline.check_mlflow_task.retries == 3
    assert pipeline.check_mlflow_task.retry_delay_seconds == [2, 4, 8]
    assert pipeline.check_mlflow_task.retry_jitter_factor == 0.5

    for task_name in (
        "configuration_provenance",
        "validate",
        "prepare",
        "check_mlflow",
        "train",
        "evaluate",
        "gate",
    ):
        task_name_for_call = (
            "mlflow-health-check" if task_name == "check_mlflow" else task_name
        )
        monkeypatch.setattr(
            pipeline,
            f"{task_name}_task",
            lambda *args, task_name=task_name_for_call: calls.append(task_name)
            or (
                {
                    "train_params": {},
                    "provenance": {},
                }
                if task_name == "configuration_provenance"
                else {"verdict": "GO"}
                if task_name == "gate"
                else None
            ),
        )

    result = pipeline.training_pipeline.fn(require_committed_config=True)

    assert calls == [
        "configuration_provenance",
        "validate",
        "prepare",
        "mlflow-health-check",
        "train",
        "evaluate",
        "gate",
    ]
    assert result == {"verdict": "GO"}


def test_scheduled_config_task_rejects_uncommitted_params(monkeypatch):
    snapshot = (
        {"n_estimators": 202},
        {
            "params_yaml_git_status": "uncommitted",
            "params_yaml_git_commit": "abc123",
            "params_yaml_sha256": "hash",
        },
    )
    monkeypatch.setattr(
        pipeline,
        "load_training_config",
        lambda: snapshot,
    )

    assert pipeline.configuration_provenance_task.fn(
        require_committed_config=False
    ) == {"train_params": snapshot[0], "provenance": snapshot[1]}

    try:
        pipeline.configuration_provenance_task.fn(require_committed_config=True)
    except RuntimeError as error:
        assert "git add params.yaml" in str(error)
    else:
        raise AssertionError("Scheduled config task accepted uncommitted params.")


def test_train_task_passes_the_recorded_config_to_training(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        pipeline,
        "train",
        lambda params, provenance: captured.update(
            {"params": params, "provenance": provenance}
        )
        or "run-id",
    )
    train_params = {"n_estimators": 202}
    provenance = {
        "params_yaml_git_status": "uncommitted",
        "params_yaml_git_commit": "abc123",
        "params_yaml_sha256": "hash",
    }

    result = pipeline.train_task.fn(train_params, provenance)

    assert result == "run-id"
    assert captured == {"params": train_params, "provenance": provenance}


def test_mlflow_health_check_retries_only_transient_errors():
    retry_condition = pipeline._retry_mlflow_health_check

    assert retry_condition(None, None, _FailedState(urllib.error.URLError("offline")))
    assert retry_condition(
        None,
        None,
        _FailedState(urllib.error.HTTPError("url", 503, "unavailable", None, None)),
    )
    assert not retry_condition(
        None,
        None,
        _FailedState(urllib.error.HTTPError("url", 404, "not found", None, None)),
    )


def test_mlflow_health_check_task_run_records_retry_attempts(monkeypatch):
    attempts = []

    def flaky_urlopen(*args, **kwargs):
        task_run_context = TaskRunContext.get()
        assert task_run_context is not None
        attempts.append(task_run_context.task_run.run_count)
        if len(attempts) == 1:
            raise urllib.error.URLError("temporary outage")
        return nullcontext()

    monkeypatch.delenv("PREFECT_API_URL", raising=False)
    monkeypatch.setattr(pipeline.urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(
        pipeline.check_mlflow_task,
        "retry_delay_seconds",
        [0, 0, 0],
    )

    @flow
    def run_health_check():
        return pipeline.check_mlflow_task(return_state=True)

    with prefect_test_harness():
        state = run_health_check()

    assert state.is_completed()
    assert attempts == [1, 2]


def test_flow_failure_hook_writes_task_history(monkeypatch, tmp_path):
    task_runs = [
        SimpleNamespace(
            name="configuration-provenance-005",
            state_name="Completed",
            start_time=datetime(2026, 11, 27, 13, 0, tzinfo=timezone.utc),
            created=datetime(2026, 11, 27, 13, 0, tzinfo=timezone.utc),
        ),
        SimpleNamespace(
            name="validate-03a",
            state_name="Completed",
            start_time=datetime(2026, 11, 27, 13, 1, tzinfo=timezone.utc),
            created=datetime(2026, 11, 27, 13, 1, tzinfo=timezone.utc),
        ),
        SimpleNamespace(
            name="prepare-f44",
            state_name="Completed",
            start_time=datetime(2026, 11, 27, 13, 2, tzinfo=timezone.utc),
            created=datetime(2026, 11, 27, 13, 2, tzinfo=timezone.utc),
        ),
        SimpleNamespace(
            name="mlflow-health-check-981",
            state_name="Failed",
            start_time=datetime(2026, 11, 27, 13, 3, tzinfo=timezone.utc),
            created=datetime(2026, 11, 27, 13, 3, tzinfo=timezone.utc),
        ),
    ]

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read_task_runs(self, **_):
            return task_runs

    log_path = tmp_path / "flow_failures.jsonl"
    monkeypatch.setattr(pipeline, "FAILURE_LOG_PATH", log_path)
    monkeypatch.setattr(pipeline, "get_client", lambda **_: FakeClient())

    pipeline.record_flow_failure(
        pipeline.training_pipeline,
        SimpleNamespace(id=uuid4(), name="demo-run", deployment_id=None),
        SimpleNamespace(name="Failed", message="HTTP Error 404"),
    )

    record = json.loads(log_path.read_text(encoding="utf-8"))
    assert record["flow_run_name"] == "demo-run"
    assert record["state"] == "Failed"
    assert record["failure"] == "HTTP Error 404"
    assert [task["task"] for task in record["tasks"]] == [
        "configuration-provenance",
        "validate",
        "prepare",
        "mlflow-health-check",
    ]
    assert [task["state"] for task in record["tasks"]] == [
        "Completed",
        "Completed",
        "Completed",
        "Failed",
    ]
    assert record["not_started"] == ["train", "evaluate", "gate"]
    assert pipeline.record_flow_failure in pipeline.training_pipeline.on_failure_hooks
