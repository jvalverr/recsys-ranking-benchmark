"""They verify load-test sampling and aggregate reporting without contacting Docker."""
from __future__ import annotations

import pytest

from scripts.benchmark_serving import make_payloads, percentile, markdown_report


def test_request_mix_is_fixed_and_nonidentifying():
    values = make_payloads("movielens-1m", "rrf", ["a", "b"], 100, 42, .25, 10)
    assert values == make_payloads("movielens-1m", "rrf", ["a", "b"], 100, 42, .25, 10)
    assert sum(x["user_id"].startswith("__stage09") for x in values) == 25
    assert set(x["user_id"] for x in values) == {"a", "b", "__stage09_load_test_unknown_user__"}


def test_percentile_has_no_fabricated_value_for_empty_sample():
    assert percentile([], 95) is None
    assert percentile([5.0], 95) == 5.0


def test_load_report_does_not_expose_user_identifiers():
    measurements = {
        "successful": 1, "requests": 1, "concurrency": 1, "error_rate": 0.0,
        "throughput_rps": 100.0,
        "client_http_latency_ms": {"p50": 2., "p95": 3., "p99": 4.},
        "memory": {"peak_sampled_mb": None},
    }
    report = markdown_report({"results": [
        {"dataset": "movielens-1m", "method": "rrf", "measurements": measurements}
    ]})
    assert "movielens-1m" in report and "n/a" in report
    assert "user_id" not in report


def test_concurrent_load_aggregates_cold_and_historical_profiles(monkeypatch):
    """They separate fallback and HTTP latency by profile without exposing IDs."""
    from scripts import benchmark_serving as bench

    class FakeMemory:
        def __init__(self, *args, **kwargs):
            pass
        def start(self):
            pass
        def finish(self):
            return {"scope": "test", "memory_available": False,
                    "baseline_mb": None, "peak_sampled_mb": None}

    def fake_request(base, payload):
        cold = payload["user_id"] == bench.UNKNOWN
        return {"ok": True, "status": 200, "elapsed_ms": 2.0 if cold else 5.0,
                "fallback": cold, "profile": "cold" if cold else "historical",
                "in_process_ms": 1.0}

    monkeypatch.setattr(bench, "ContainerMemory", FakeMemory)
    monkeypatch.setattr(bench, "request", fake_request)
    payloads = bench.make_payloads("movielens-1m", "rrf", ["u1"], 40, 42, .25, 10)
    summary = bench.run_group("http://127.0.0.1:8000", payloads, workers=4, warmups=3)
    assert summary["requests"] == summary["successful"] == 40
    assert summary["errors"] == 0
    assert summary["fallback_rate"] == pytest.approx(.25)
    assert summary["by_profile"]["cold"]["requests"] == 10
    assert summary["by_profile"]["cold"]["http_p95_ms"] == pytest.approx(2.)
    assert summary["by_profile"]["historical"]["http_p95_ms"] == pytest.approx(5.)
