"""Verify numerical parity between Docker HTTP serving and the local fitted models.

They compare on-demand Top-K inference using identical frozen serving bundles.
No validation or test labels are loaded, and no individual user IDs are reported.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from recsys.inference import METHODS
from recsys.serving import DATASETS, ModelRegistry, ServingSettings


COLD_USER = "__stage08_parity_unknown_user__"
COMPARABLE_FIELDS = (
    "dataset", "user_id", "model", "score_type", "cutoff_utc",
    "top_k", "candidate_count", "user_known", "historical_items",
    "positive_historical_items", "known_collaborative_seeds", "fallback_reason",
)


def request_json(url: str, payload: dict | None = None) -> dict:
    """They call the published Docker HTTP boundary, not a local in-process test client."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if os.getenv("RECSYS_API_KEY"):
        headers["X-API-Key"] = os.environ["RECSYS_API_KEY"]
    request = Request(
        url,
        data=body,
        method="POST" if payload is not None else "GET",
        headers=headers,
    )
    try:
        with urlopen(request, timeout=45) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} from {url}")
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(
            f"HTTP {exc.code} from {url}: {exc.read().decode('utf-8')[:300]}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Docker API is unreachable at {url}: {exc}") from exc


def docker_runtime() -> dict:
    """They prove that Compose has a running container and query its own interpreter."""
    status = subprocess.run(
        ["docker", "compose", "ps", "--services", "--status", "running"],
        text=True, capture_output=True, check=True,
    )
    if "recsys-api" not in status.stdout.splitlines():
        raise RuntimeError("Docker Compose service recsys-api is not running")

    expression = (
        "import json,sys,numpy,sklearn,lightgbm; "
        "print(json.dumps({'python':sys.version.split()[0],"
        "'numpy':numpy.__version__,'scikit_learn':sklearn.__version__,"
        "'lightgbm':lightgbm.__version__}))"
    )
    result = subprocess.run(
        ["docker", "compose", "exec", "-T", "recsys-api", "python", "-c", expression],
        text=True, capture_output=True, check=True,
    )
    return json.loads(result.stdout.strip())


def find_known_user(snapshot: Path) -> str:
    """They select a real pre-cutoff user without assuming a published user ID is known."""
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    with closing(sqlite3.connect(f"file:{snapshot.resolve()}?mode=ro", uri=True)) as con:
        record = con.execute(
            """
            SELECT user_id
            FROM user_items
            GROUP BY user_id
            HAVING SUM(positive) >= 5
            ORDER BY COUNT(*) DESC, user_id
            LIMIT 1
            """
        ).fetchone()
    if record is None:
        raise RuntimeError(f"No known user with sufficient positive history in {snapshot}")
    return str(record[0])


def compare_inference(
    local: dict, remote: dict, *, rtol: float, atol: float
) -> tuple[int, float]:
    """They require identical candidates, ordering and provenance, allowing tiny FP drift."""
    for field in COMPARABLE_FIELDS:
        if local[field] != remote[field]:
            raise AssertionError(
                f"{local['dataset']}/{local['model']}: {field} differs: "
                f"local={local[field]!r}, docker={remote[field]!r}"
            )

    expected = local["recommendations"]
    observed = remote["recommendations"]
    if len(expected) != len(observed):
        raise AssertionError(
            f"{local['dataset']}/{local['model']}: different recommendation counts "
            f"({len(expected)} versus {len(observed)})"
        )
    if len({row["item_id"] for row in observed}) != len(observed):
        raise AssertionError("Docker produced duplicate recommendation items")

    max_abs_delta = 0.0
    for rank, (reference, actual) in enumerate(zip(expected, observed), start=1):
        for field in ("rank", "item_id", "retrieval_rank", "sources"):
            if reference[field] != actual[field]:
                raise AssertionError(
                    f"{local['dataset']}/{local['model']}, Top-{rank}: "
                    f"{field} differs: local={reference[field]!r}, "
                    f"docker={actual[field]!r}"
                )
        a, b = float(reference["score"]), float(actual["score"])
        if not (math.isfinite(a) and math.isfinite(b)):
            raise AssertionError("Non-finite recommendation score")
        max_abs_delta = max(max_abs_delta, abs(a - b))
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
            raise AssertionError(
                f"{local['dataset']}/{local['model']}, Top-{rank}: "
                f"model score differs (local={a:.12g}, docker={b:.12g})"
            )
    return len(observed), max_abs_delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument(
        "--report", type=Path,
        default=Path("reports/serving/docker_inference_parity.json"),
    )
    args = parser.parse_args()
    if args.top_k < 1 or args.top_k > 50:
        parser.error("top-k must be between 1 and 50")
    if not (math.isfinite(args.rtol) and math.isfinite(args.atol)):
        parser.error("tolerances must be finite")
    if args.rtol < 0 or args.atol < 0:
        parser.error("tolerances cannot be negative")

    root = args.project_root.resolve()
    runtime = docker_runtime()
    base_url = args.url.rstrip("/")
    readiness = request_json(f"{base_url}/health")
    if readiness.get("status") != "ready" or readiness.get("datasets_loaded") != 3:
        raise AssertionError(f"Docker API not ready for all datasets: {readiness}")

    # They intentionally compare against the host's original serving bundles,
    # independent of a possible RECSYS_BUNDLE_ROOT override in the shell.
    settings = ServingSettings.from_toml(root / "configs" / "serving.toml")
    settings = replace(settings, bundle_root=root / "artifacts" / "serving")
    local_registry = ModelRegistry(settings)
    if set(local_registry.engines) != set(DATASETS):
        raise AssertionError("The local registry did not load all three serving bundles")

    before = request_json(f"{base_url}/metrics")
    cases = 0
    scored_items = 0
    largest_score_delta = 0.0
    reference_repeat = None

    for dataset in DATASETS:
        known = find_known_user(
            root / "artifacts" / "serving" / dataset / "snapshot.sqlite"
        )
        if local_registry.get(dataset).history.user(COLD_USER).known:
            raise AssertionError("Synthetic cold-user ID unexpectedly exists in snapshot")

        for scenario, user_id in (("unknown", COLD_USER), ("historical", known)):
            for model in METHODS:
                payload = {
                    "dataset": dataset,
                    "user_id": user_id,
                    "top_k": args.top_k,
                    "model": model,
                }
                remote = request_json(f"{base_url}/recommend", payload)
                local = local_registry.get(dataset).recommend(
                    user_id=user_id, model=model, top_k=args.top_k
                )
                if bool(remote["user_known"]) != (scenario == "historical"):
                    raise AssertionError(f"Incorrect {scenario}-user detection for {dataset}")
                if scenario == "historical" and int(remote["positive_historical_items"]) < 5:
                    raise AssertionError(f"Missing positive historical evidence for {dataset}")
                if scenario == "unknown" and remote["fallback_reason"] != "unknown_user":
                    raise AssertionError(f"Missing cold-start fallback for {dataset}")

                engine = local_registry.get(dataset)
                if scenario == "historical" and engine.index.config.seen_policy == "all":
                    seen = engine.history.user(user_id).seen
                    if any(r["item_id"] in seen for r in remote["recommendations"]):
                        raise AssertionError("The API recommended an excluded historical item")

                count, drift = compare_inference(
                    local, remote, rtol=args.rtol, atol=args.atol
                )
                cases += 1
                scored_items += count
                largest_score_delta = max(largest_score_delta, drift)

                if dataset == "amazon-video-games" and scenario == "historical" and model == "logistic":
                    reference_repeat = (payload, remote, local)
            print(f"PASS: {dataset} — {scenario} user, all {len(METHODS)} methods")

    # They verify repeated inference gives the same ranking independent of elapsed time.
    if reference_repeat is None:
        raise AssertionError("Reproducibility scenario not reached")
    payload, first, reference = reference_repeat
    repeated = request_json(f"{base_url}/recommend", payload)
    compare_inference(reference, repeated, rtol=args.rtol, atol=args.atol)
    compare_inference(first, repeated, rtol=args.rtol, atol=args.atol)
    print("PASS: Repeated Docker inference produces identical recommendations")

    after = request_json(f"{base_url}/metrics")
    expected_calls = cases + 1
    if after["requests_total"] < before["requests_total"] + expected_calls:
        raise AssertionError("Docker operational counters did not record all successful requests")
    print("PASS: Docker operational metrics updated")

    output = {
        "status": "passed",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": "host direct engine versus Docker HTTP API, same frozen bundles",
        "datasets": list(DATASETS),
        "models": list(METHODS),
        "user_scenarios": ["unknown", "historical"],
        "top_k": args.top_k,
        "compared_scenarios": cases,
        "compared_recommendations": scored_items,
        "max_absolute_score_difference": largest_score_delta,
        "score_relative_tolerance": args.rtol,
        "score_absolute_tolerance": args.atol,
        "deterministic_repeat": True,
        "host_versions": {
            "python": sys.version.split()[0],
            "numpy": version("numpy"),
            "scikit_learn": version("scikit-learn"),
            "lightgbm": version("lightgbm"),
        },
        "docker_versions": runtime,
        "notes": [
            "No individual user identifiers or interaction histories are exported.",
            "Timing values are intentionally excluded from numerical parity checks.",
            "This is functional inference parity, not a stress or production load test.",
            "Passing these inputs does not establish general Python-version portability.",
            "No validation or final-test relevance labels are accessed.",
        ],
    }
    report = args.report if args.report.is_absolute() else root / args.report
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    print(f"PASS: {cases} paired scenarios and {scored_items} recommendations")
    print(f"PASS: Largest absolute score delta = {largest_score_delta:.3g}")
    print(f"Report: {report}")
    print("\nDOCKER NUMERICAL INFERENCE PARITY: PASSED")


if __name__ == "__main__":
    main()
