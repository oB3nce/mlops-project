from pathlib import Path

import yaml


def test_slo_queries_only_post_predict_requests():
    project_root = Path(__file__).resolve().parents[1]
    slo = yaml.safe_load((project_root / "slo.yaml").read_text(encoding="utf-8"))

    good_requests = slo["indicator"]["good_requests"]
    valid_requests = slo["indicator"]["valid_requests"]
    for query in (good_requests, valid_requests):
        assert 'method="POST"' in query
        assert 'route="/predict"' in query

    assert 'status_code="200"' in good_requests
    assert 'status_code!="422"' in valid_requests
