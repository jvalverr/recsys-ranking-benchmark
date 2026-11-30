"""They test the benchmark CLI against synthetic saved Stage 03–05 artifacts."""

import hashlib
import json

import pandas as pd
import pytest


def sha(path):
    """They reproduce the fingerprint contract of the completed pipeline."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_json(path, payload):
    """They store transparent synthetic manifests for integration tests."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def test_validation_benchmark_end_to_end(tmp_path):
    """They enforce matched cohorts, saved-metric consistency and no test access."""

    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")

    from scripts.benchmark import run_benchmark
    from recsys.evaluation import evaluate_rankings

    dataset = "movielens-1m"

    base = (
        tmp_path / "data" / "processed" / dataset
    )

    modeling = base / "modeling"
    saved = base / "ranking" / "validation"

    retrieval = (
        tmp_path / "artifacts" / "retrieval" / dataset
    )

    ranker = (
        tmp_path / "artifacts" / "ranking" / dataset
    )

    for directory in (
        modeling,
        saved,
        retrieval,
        ranker,
    ):
        directory.mkdir(parents=True)

    # They construct one common candidate pool for
    # all ranking models, including a user without candidates.
    scores = pd.DataFrame(
        [
            ("u1", "a", 1, .2, .1, .9),
            ("u1", "b", 2, .8, .9, .1),
            ("u2", "a", 1, .7, .8, .5),
            ("u2", "c", 2, .1, .1, .9),
        ],
        columns=[
            "user_id",
            "item_id",
            "retrieval_rank",
            "logistic",
            "lightgbm_classifier",
            "lambdamart",
        ],
    )

    queries = pd.DataFrame(
        [
            ("u1", 1, 2, 1.0, 1, 1),
            ("u2", 2, 2, 0.5, 1, 1),
            ("u3", 1, 0, 0.0, 0, 0),
        ],
        columns=[
            "user_id",
            "targets",
            "candidates",
            "candidate_recall",
            "catalog_target_count",
            "target_eligible_count",
        ],
    )

    outcomes = {
        "u1": {"b"},
        "u2": {"a", "z"},
        "u3": {"z"},
    }

    saved_metrics, _, _ = evaluate_rankings(
        scores,
        queries,
        outcomes,
        k=2,
        catalog_size=3,
    )

    saved_metrics.to_parquet(
        saved / "user_metrics.parquet",
        index=False,
    )

    scores.to_parquet(
        saved / "candidate_scores.parquet",
        index=False,
    )

    evaluation_rows = [
        (
            user,
            item,
            1,
        )
        for user, relevant in outcomes.items()
        for item in relevant
    ]

    pd.DataFrame(
        evaluation_rows,
        columns=[
            "user_id",
            "item_id",
            "relevance_label",
        ],
    ).to_parquet(
        modeling / "validation.parquet",
        index=False,
    )

    train = pd.DataFrame(
        [
            ("u1", "a", 1),
            ("u2", "a", 1),
            ("u2", "c", 0),
        ],
        columns=[
            "user_id",
            "item_id",
            "relevance_label",
        ],
    )

    train.to_parquet(
        modeling / "train.parquet",
        index=False,
    )

    pd.DataFrame({
        "user_id": [
            "u1",
            "u2",
        ],
        "train_events": [
            1,
            2,
        ],
    }).to_parquet(
        modeling / "train_user_counts.parquet",
        index=False,
    )

    train.to_parquet(
        base / "events.parquet",
        index=False,
    )

    # They use a synthetic index fingerprint because
    # latency reconstruction is disabled in this test.
    neighbors = retrieval / "neighbors.npz"

    neighbors.write_bytes(
        b"synthetic-no-latency-graph"
    )

    save_json(
        retrieval / "catalog.json",
        {
            "items": [
                "a",
                "b",
                "c",
            ],
        },
    )

    save_json(
        modeling / "manifest.json",
        {
            "dataset": dataset,
            "source": {
                "sha256": sha(
                    base / "events.parquet"
                ),
            },
        },
    )

    save_json(
        retrieval / "fit_manifest.json",
        {
            "dataset": dataset,

            "source_train_sha256": sha(
                modeling / "train.parquet"
            ),

            "source_modeling_manifest_sha256": sha(
                modeling / "manifest.json"
            ),

            "fit_elapsed_seconds": 2.0,
        },
    )

    save_json(
        ranker / "fit_summary.json",
        {
            "dataset": dataset,

            "stage03_manifest_sha256": sha(
                modeling / "manifest.json"
            ),

            "source_event_sha256": sha(
                base / "events.parquet"
            ),

            "stage04_neighbors_sha256": sha(
                neighbors
            ),

            "configuration": {
                "top_k": 2,
            },

            "elapsed_seconds": 3.0,
        },
    )

    save_json(
        ranker / "models.json",
        {
            "configuration": {
                "top_k": 2,
            },
            "features": [],
        },
    )

    save_json(
        saved / "summary.json",
        {
            "dataset": dataset,
            "split": "validation",

            "model_provenance": sha(
                neighbors
            ),

            "positive_target_user_population": 3,
        },
    )

    config = (
        tmp_path / "configs" / "evaluation.toml"
    )

    config.parent.mkdir()

    config.write_text(
        "[evaluation]\n"
        "k = 2\n"
        "bootstrap_replicates = 100\n"
        "permutation_replicates = 100\n"
        "min_segment_users = 1\n",
        encoding="utf-8",
    )

    # They validate the full statistical workflow
    # without regenerating feature matrices or models.
    output = run_benchmark(
        root=tmp_path,
        dataset=dataset,
        config_path=config,
        measure_latency=False,
        publish_report=False,
    )

    assert output[
        "coverage"
    ]["evaluated_users"] == 3

    assert output[
        "coverage"
    ]["candidate_recall_micro"] == pytest.approx(
        0.5
    )

    assert len(
        output[
            "paired_comparisons_vs_rrf"
        ]
    ) == 3

    assert not output["latency"]

    generated = (
        base / "benchmark" / "validation"
    )

    assert (
        generated / "summary.json"
    ).is_file()

    assert (
        generated / "per_user_metrics.parquet"
    ).is_file()

    assert not (
        base / "modeling" / "test.parquet"
    ).exists()

    # They protect existing reports from accidental
    # overwriting by subsequent benchmark executions.
    with pytest.raises(FileExistsError):

        run_benchmark(
            root=tmp_path,
            dataset=dataset,
            config_path=config,
            measure_latency=False,
            publish_report=False,
        )
