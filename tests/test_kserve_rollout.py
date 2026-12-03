from __future__ import annotations

from types import SimpleNamespace

import pytest

from mlops_project import kserve_rollout


def test_promote_requires_candidate_at_configured_canary_percent(monkeypatch):
    patched: list[int] = []
    monkeypatch.setattr(kserve_rollout, "_load_canary_percent", lambda: 10)
    monkeypatch.setattr(kserve_rollout, "_isvc", lambda: {})
    monkeypatch.setattr(
        kserve_rollout,
        "_traffic_rows",
        lambda _: [{"version": "v2", "percent": 0}],
    )
    monkeypatch.setattr(
        kserve_rollout,
        "_patch_canary_percent",
        lambda percent: patched.append(percent),
    )

    with pytest.raises(RuntimeError, match="expected its canary at 10%, currently 0%"):
        kserve_rollout._promote()

    assert patched == []


def test_promote_smokes_before_setting_full_traffic(monkeypatch):
    patched: list[int] = []
    waited_for: list[tuple[str, int]] = []
    monkeypatch.setattr(kserve_rollout, "_load_canary_percent", lambda: 10)
    monkeypatch.setattr(kserve_rollout, "_isvc", lambda: {})
    monkeypatch.setattr(
        kserve_rollout,
        "_traffic_rows",
        lambda _: [{"version": "v2", "percent": 10}],
    )
    monkeypatch.setattr(
        kserve_rollout,
        "_run_candidate_smoke",
        lambda version: version == "v2",
    )
    monkeypatch.setattr(
        kserve_rollout,
        "_patch_canary_percent",
        lambda percent: patched.append(percent),
    )
    monkeypatch.setattr(
        kserve_rollout,
        "_wait_for_percent",
        lambda version, percent: waited_for.append((version, percent)) or [],
    )

    kserve_rollout._promote()

    assert patched == [100]
    assert waited_for == [("v2", 100)]


def test_promote_does_not_shift_traffic_after_smoke_failure(monkeypatch):
    patched: list[int] = []
    monkeypatch.setattr(kserve_rollout, "_load_canary_percent", lambda: 10)
    monkeypatch.setattr(kserve_rollout, "_isvc", lambda: {})
    monkeypatch.setattr(
        kserve_rollout,
        "_traffic_rows",
        lambda _: [{"version": "v2", "percent": 10}],
    )
    monkeypatch.setattr(
        kserve_rollout,
        "_run_candidate_smoke",
        lambda _: False,
    )
    monkeypatch.setattr(
        kserve_rollout,
        "_patch_canary_percent",
        lambda percent: patched.append(percent),
    )

    with pytest.raises(SystemExit) as exc_info:
        kserve_rollout._promote()

    assert exc_info.value.code == 1
    assert patched == []


def test_in_cluster_measurement_reports_status_and_p95(monkeypatch, capsys):
    class FakeTransport:
        def __init__(self, url, timeout):
            self.responses = iter(
                [
                    SimpleNamespace(
                        status_code=200,
                        payload={"model_version": "v1", "prediction": "No"},
                    ),
                    SimpleNamespace(
                        status_code=200,
                        payload={"model_version": "v2", "prediction": "Yes"},
                    ),
                ]
            )

        def post(self, path, record):
            return next(self.responses)

    times = iter((0.0, 0.01, 1.0, 1.02))
    monkeypatch.setattr(kserve_rollout, "EndpointTransport", FakeTransport)
    monkeypatch.setattr(
        kserve_rollout,
        "BEHAVIOR_RECORDS",
        [(None, {"record": 1}, None)],
    )
    monkeypatch.setattr(kserve_rollout.time, "perf_counter", lambda: next(times))

    kserve_rollout._measure_in_cluster(2, "http://example.test")

    output = capsys.readouterr().out
    assert 'HTTP status counts: {"200": 2}' in output
    assert "HTTP errors: 0/2 (0.00%); 5xx: 0" in output
    assert "p95 request latency: 20.00 ms" in output


def test_in_cluster_measurement_fails_after_reporting_non_2xx(monkeypatch, capsys):
    class FakeTransport:
        def __init__(self, url, timeout):
            self.responses = iter([SimpleNamespace(status_code=503, payload={})])

        def post(self, path, record):
            return next(self.responses)

    times = iter((0.0, 0.005))
    monkeypatch.setattr(kserve_rollout, "EndpointTransport", FakeTransport)
    monkeypatch.setattr(
        kserve_rollout,
        "BEHAVIOR_RECORDS",
        [(None, {"record": 1}, None)],
    )
    monkeypatch.setattr(kserve_rollout.time, "perf_counter", lambda: next(times))

    with pytest.raises(RuntimeError, match="1 of 1 in-cluster requests were not 2xx"):
        kserve_rollout._measure_in_cluster(1, "http://example.test")

    output = capsys.readouterr().out
    assert 'HTTP status counts: {"503": 1}' in output
    assert "HTTP errors: 1/1 (100.00%); 5xx: 1" in output
