"""Verify the Docker Compose recommendation service through real HTTP requests."""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import subprocess

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DATASETS = (
    "movielens-1m",
    "retailrocket",
    "amazon-video-games",
)


def http_json(base, method, endpoint, payload=None):
    """They request structured responses from the deployed API."""

    body = (
        None
        if payload is None
        else json.dumps(payload).encode("utf-8")
    )

    headers = (
        {"Content-Type": "application/json"}
        if body is not None
        else {}
    )

    if os.getenv("RECSYS_API_KEY"):
        headers["X-API-Key"] = os.environ["RECSYS_API_KEY"]

    req = Request(
        base.rstrip("/") + endpoint,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(req, timeout=30) as response:
            return response.status, json.load(response)

    except HTTPError as exc:
        return (
            exc.code,
            json.loads(exc.read().decode("utf-8")),
        )

    except URLError as exc:
        raise RuntimeError(
            f"Cannot contact {endpoint}: {exc}"
        ) from exc


def require_ok(base, endpoint, payload=None):
    """They fail on unsuccessful HTTP responses."""

    method = "POST" if payload is not None else "GET"

    status, document = http_json(
        base, method, endpoint, payload
    )

    if status != 200:
        raise AssertionError(
            f"{method} {endpoint}: HTTP {status}: {document}"
        )

    return document


def verify_recommendations(document, dataset, model, k):
    """They validate recommendation uniqueness, scores, and ranking positions."""

    assert document["dataset"] == dataset
    assert document["model"] == model
    assert document["top_k"] == k

    recs = document["recommendations"]

    assert document["candidate_count"] >= 1
    assert 1 <= len(recs) <= k
    assert document["candidate_count"] >= len(recs)

    assert [r["rank"] for r in recs] == list(
        range(1, len(recs) + 1)
    )

    item_ids = [str(r["item_id"]) for r in recs]

    assert len(item_ids) == len(set(item_ids)), (
        "Duplicate recommendations"
    )

    for rec in recs:
        assert math.isfinite(float(rec["score"]))
        assert int(rec["retrieval_rank"]) >= 1
        assert rec["sources"]

    assert (
        document["timing_ms"]["in_process_total"] >= 0
    )

    return recs


def historical_users(database):
    """They identify users using only the frozen SQLite snapshot."""

    if not database.is_file():
        raise FileNotFoundError(database)

    with sqlite3.connect(
        f"file:{database.resolve()}?mode=ro",
        uri=True,
    ) as con:

        rows = con.execute(
            """
            SELECT user_id
            FROM user_items
            GROUP BY user_id
            HAVING SUM(
                CASE WHEN positive = 1 THEN 1 ELSE 0 END
            ) >= 5
            ORDER BY COUNT(*) DESC, user_id
            LIMIT 50
            """
        ).fetchall()

    if not rows:
        raise AssertionError(
            "No suitable historical users found"
        )

    return [str(row[0]) for row in rows]


def verify_container():
    """They verify the Compose service and request readiness from inside the container."""

    proc = subprocess.run(
        [
            "docker", "compose", "ps",
            "--services", "--status", "running",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "recsys-api" in proc.stdout.splitlines(), (
        "The recsys-api Compose service is not running"
    )

    subprocess.run(
        [
            "docker", "compose", "exec", "-T",
            "recsys-api", "python", "-c",

            "import json, urllib.request; "
            "r=json.load(urllib.request.urlopen("
            "'http://127.0.0.1:8000/health')); "
            "assert r['status']=='ready'; "
            "print('Container-internal health: PASS')",
        ],
        check=True,
    )


def main():
    """They verify cold-start, personalized and supervised HTTP inference."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
    )

    args = parser.parse_args()

    verify_container()

    base = args.url

    health = require_ok(base, "/health")

    assert health["status"] == "ready"
    assert health["datasets_loaded"] == len(DATASETS)

    models = require_ok(base, "/models")

    assert {
        entry["dataset"]
        for entry in models["datasets"]
    } == set(DATASETS)

    before = require_ok(base, "/metrics")
    calls = 0

    print("PASS: Container, health, models and metrics")

    # They verify that every dataset serves a real
    # non-personalized fallback for an unknown user.
    for dataset in DATASETS:

        result = require_ok(
            base,
            "/recommend",
            {
                "dataset": dataset,
                "user_id": "__stage08_docker_cold_start__",
                "top_k": 5,
                "model": "rrf",
            },
        )

        calls += 1

        verify_recommendations(
            result, dataset, "rrf", 5
        )

        assert result["user_known"] is False
        assert result["fallback_reason"] == "unknown_user"

        print(f"PASS: {dataset} cold-start fallback")

    # They verify an actual persisted supervised model.
    result = require_ok(
        base,
        "/recommend",
        {
            "dataset": "movielens-1m",
            "user_id": "__stage08_docker_cold_start__",
            "top_k": 10,
            "model": "logistic",
        },
    )

    calls += 1

    verify_recommendations(
        result, "movielens-1m", "logistic", 10
    )

    print("PASS: Logistic Regression inference")

    # They select a known user from the original frozen snapshot.
    database = (
        args.project_root
        / "artifacts"
        / "serving"
        / "movielens-1m"
        / "snapshot.sqlite"
    )

    selected_user = None

    for user_id in historical_users(database):

        result = require_ok(
            base,
            "/recommend",
            {
                "dataset": "movielens-1m",
                "user_id": user_id,
                "top_k": 50,
                "model": "rrf",
            },
        )

        calls += 1

        if (
            result["user_known"]
            and result["positive_historical_items"] > 0
            and result["known_collaborative_seeds"] > 0
        ):

            recommendations = verify_recommendations(
                result, "movielens-1m", "rrf", 50
            )

            if any(
                "knn" in item["sources"]
                for item in recommendations
            ):
                selected_user = user_id
                break

    assert selected_user is not None, (
        "No historical user showed kNN contribution in Top-50"
    )

    personalized = require_ok(
        base,
        "/recommend",
        {
            "dataset": "movielens-1m",
            "user_id": selected_user,
            "top_k": 10,
            "model": "logistic",
        },
    )

    calls += 1

    verify_recommendations(
        personalized, "movielens-1m", "logistic", 10
    )

    assert personalized["user_known"] is True
    assert personalized["known_collaborative_seeds"] > 0

    print(
        "PASS: Historical user, collaborative retrieval "
        "and supervised reranking"
    )

    # They require invalid requests to fail with a client error.
    status, _ = http_json(
        base,
        "POST",
        "/recommend",
        {
            "dataset": "movielens-1m",
            "user_id": "__stage08_docker_cold_start__",
            "top_k": 0,
            "model": "rrf",
        },
    )

    assert 400 <= status < 500

    print(f"PASS: Invalid request rejected (HTTP {status})")

    # They verify the operational counters changed.
    after = require_ok(base, "/metrics")

    assert (
        after["requests_total"]
        >= before["requests_total"] + calls
    )

    assert (
        after["errors_total"]
        >= before["errors_total"]
    )

    print("PASS: Operational monitoring")
    print("\nDOCKER INFERENCE SMOKE TEST: PASSED")


if __name__ == "__main__":
    main()
