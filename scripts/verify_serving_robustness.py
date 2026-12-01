"""Verify real Docker API robustness without using any held-out target labels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from scripts.benchmark_serving import DATASETS, UNKNOWN, historical_user_ids


def api(base: str, method: str, path: str, payload: dict | None = None,
        *, override_key: str | None = None) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    token = override_key if override_key is not None else os.getenv("RECSYS_API_KEY", "")
    if token:
        headers["X-API-Key"] = token
    request = Request(base.rstrip("/") + path, method=method, headers=headers,
                      data=None if payload is None else json.dumps(payload).encode("utf-8"))
    try:
        with urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def stable_result(document: dict) -> dict:
    """They compare deterministic outputs, ignoring naturally variable timings."""
    return {k: v for k, v in document.items() if k not in ("timing_ms",)}


def run(root: Path, base: str) -> dict:
    outcomes = {}
    status, health = api(base, "GET", "/health")
    if status != 200 or health.get("status") != "ready" or health.get("datasets_loaded") != 3:
        raise AssertionError(f"API not ready: {status} {health}")
    outcomes["startup_and_health"] = "PASS"
    for dataset in DATASETS:
        known = historical_user_ids(root / f"artifacts/serving/{dataset}/snapshot.sqlite", 1)[0]
        for label, user_id in (("cold", UNKNOWN), ("historical", known)):
            payload = {"dataset": dataset, "user_id": user_id, "model": "rrf", "top_k": 10}
            one_status, one = api(base, "POST", "/recommend", payload)
            two_status, two = api(base, "POST", "/recommend", payload)
            if one_status != 200 or two_status != 200:
                raise AssertionError(f"Inference failed for {dataset}/{label}")
            if one.get("user_known") != (label == "historical"):
                raise AssertionError("Wrong historical-user status")
            if label == "cold" and one.get("fallback_reason") != "unknown_user":
                raise AssertionError("Cold-start fallback not activated")
            if stable_result(one) != stable_result(two):
                raise AssertionError("Repeated inference is not deterministic")
        outcomes[f"{dataset}_cold_known_repeatability"] = "PASS"
    invalids = {
        "zero_k": {"dataset": DATASETS[0], "user_id": UNKNOWN, "top_k": 0},
        "oversized_k": {"dataset": DATASETS[0], "user_id": UNKNOWN, "top_k": 999},
        "unknown_dataset": {"dataset": "no-such-dataset", "user_id": UNKNOWN, "top_k": 10},
        "unknown_method": {"dataset": DATASETS[0], "user_id": UNKNOWN,
                           "top_k": 10, "model": "no-such-model"},
        "blank_user": {"dataset": DATASETS[0], "user_id": " ", "top_k": 10},
        "extra_field": {"dataset": DATASETS[0], "user_id": UNKNOWN,
                        "top_k": 10, "future_label": 1},
    }
    for label, payload in invalids.items():
        status, _ = api(base, "POST", "/recommend", payload)
        if status != 422:
            raise AssertionError(f"Expected HTTP 422 for {label}; received {status}")
        outcomes[f"reject_{label}"] = "PASS"
    if os.getenv("RECSYS_API_KEY"):
        status, _ = api(base, "GET", "/models", override_key="wrong-stage09-token")
        if status != 401:
            raise AssertionError("Configured API key did not reject an incorrect token")
        outcomes["reject_wrong_api_key"] = "PASS"
    status, after = api(base, "GET", "/health")
    if status != 200 or after.get("status") != "ready":
        raise AssertionError("Service failed after invalid requests")
    outcomes["health_after_invalid_requests"] = "PASS"
    return {"executed_utc": datetime.now(timezone.utc).isoformat(),
            "outcomes": outcomes, "success": True,
            "held_out_labels_accessed": False,
            "note": "Local HTTP functional resilience, not an availability or security penetration test"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if urlsplit(args.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        parser.error("Robustness checks are restricted to localhost")
    root = args.project_root.resolve()
    report = run(root, args.url)
    folder = root / "reports/serving"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "robustness.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name in report["outcomes"]:
        print(f"PASS: {name}")
    print("DOCKER SERVING ROBUSTNESS: PASSED")


if __name__ == "__main__":
    main()
