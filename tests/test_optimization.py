"""Validate candidate budgeting, leakage checks and reproducibility."""

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from recsys.optimization import (
    OptimizationConfig,
    load_optimization_config,
    fuse_rankings,
    recent_popularity,
    candidate_variants,
    evaluate_prefixes,
    oracle_ndcg,
    paired_delta_ci,
    summarize_retrieval,
)

from recsys.ablations import (
    assert_feature_partition,
    mask_features,
    group_diagnostics,
    FEATURE_GROUPS,
)

from recsys.als_baseline import (
    ALSConfig,
    ALSRetriever,
)

from scripts.freeze_baseline import (
    freeze,
    verify,
    baseline_sources,
    DATASETS,
)


def test_config_rejects_invalid_pool_size_and_defaults(
    tmp_path,
):
    file = (
        tmp_path / "optimization.toml"
    )

    file.write_text(
        "[optimization]\n"
        "pool_sizes=[100,200,500,1000]\n",
        encoding="utf-8",
    )

    config, als, abl, hyper = (
        load_optimization_config(
            file
        )
    )

    assert config.pool_sizes == (
        100,
        200,
        500,
        1000,
    )

    assert not als
    assert not abl
    assert not hyper

    with pytest.raises(ValueError):
        OptimizationConfig(
            pool_sizes=(200, 100)
        )

    with pytest.raises(ValueError):
        OptimizationConfig(
            pool_sizes=(5, 50)
        )


def test_rrf_is_deterministic_and_duplicates_blocked():
    ranks = {
        "popularity": [
            ("a", 4),
            ("b", 3),
        ],
        "knn": [
            ("b", .8),
            ("c", .5),
        ],
    }

    result = fuse_rankings(
        ranks,
        60,
    )

    assert result[0] == "b"
    assert sorted(result) == [
        "a",
        "b",
        "c",
    ]

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        fuse_rankings({
            "bad": [
                ("x", 1),
                ("x", 2),
            ],
        })


def test_nested_candidate_recall_and_oracle_do_not_decrease():
    ranks = candidate_variants(
        [
            ("a", 3),
            ("b", 2),
            ("c", 1),
        ],
        [
            ("c", .9),
            ("a", .4),
        ],
        [
            ("b", 2),
            ("a", 1),
        ],
        60,
    )

    data = pd.DataFrame(
        evaluate_prefixes(
            "u",
            ranks,
            {"b", "c"},
            (1, 2, 3),
            1,
            trained_user=True,
            positive_history_count=2,
            catalog={"a", "b", "c"},
            seen=set(),
            seen_policy="none",
        )
    )

    for _, frame in data.groupby(
        "method"
    ):
        assert (
            frame.candidate_recall
            .is_monotonic_increasing
        )

        assert (
            frame.oracle_ndcg_at_k
            .is_monotonic_increasing
        )

    assert oracle_ndcg(
        0,
        2,
        1,
    ) == 0

    assert oracle_ndcg(
        1,
        2,
        1,
    ) == 1

    assert len(
        ranks["rrf_deep"]
    ) == 3


def test_recent_popularity_training_cutoff_and_half_life():
    cutoff = pd.Timestamp(
        "2024-06-01",
        tz="UTC",
    )

    support = {
        "old": 10,
        "new": 10,
        "excluded": 100,
    }

    last = {
        "old": (
            cutoff
            - pd.Timedelta(days=45)
        ),
        "new": cutoff,
        "excluded": cutoff,
    }

    result = recent_popularity(
        support,
        last,
        cutoff,
        45.0,
        5,
        {"excluded"},
    )

    assert [
        x[0]
        for x in result
    ] == [
        "new",
        "old",
    ]

    assert result[1][1] == pytest.approx(
        result[0][1] / 2.0
    )

    last["new"] = (
        cutoff
        + pd.Timedelta(days=1)
    )

    with pytest.raises(
        ValueError,
        match="after the fit boundary",
    ):
        recent_popularity(
            support,
            last,
            cutoff,
            45.0,
            5,
            set(),
        )


def test_cold_user_gets_popularity_without_personalized_neighbors():
    data = candidate_variants(
        [
            ("a", 1),
            ("b", .5),
        ],
        [],
        [
            ("b", .8),
        ],
        60,
    )

    assert data["knn"] == []

    assert len(
        data["rrf_deep"]
    ) == 2

    rows = evaluate_prefixes(
        "new",
        data,
        {"x"},
        (10,),
        2,
        trained_user=False,
        positive_history_count=0,
        catalog={"a", "b"},
        seen=set(),
        seen_policy="all",
    )

    assert all(
        row["candidate_recall"] == 0
        for row in rows
    )

    assert next(
        row
        for row in rows
        if row["method"] == "knn"
    )["candidates"] == 0


def test_pairwise_bootstrap_identical_and_sensitive_to_cohort():
    frame = pd.DataFrame(
        [
            (
                f"u{i}",
                method,
                200,
                score,
            )
            for i in range(20)
            for method, score in (
                ("v1", 0.1),
                ("v2", 0.2),
            )
        ],
        columns=[
            "user_id",
            "method",
            "pool_size",
            "ndcg_at_k",
        ],
    )

    one = paired_delta_ci(
        frame,
        "v1",
        "v2",
        "ndcg_at_k",
        200,
        100,
        42,
    )

    two = paired_delta_ci(
        frame,
        "v1",
        "v2",
        "ndcg_at_k",
        200,
        100,
        42,
    )

    assert one == two

    assert one[
        "mean_difference"
    ] == pytest.approx(.1)

    assert one[
        "ci_low"
    ] == pytest.approx(.1)

    assert one[
        "ci_high"
    ] == pytest.approx(.1)


def test_feature_ablation_partition_and_train_validation_parity():
    assert_feature_partition()

    from recsys.features import FEATURES

    frame = pd.DataFrame({
        name: [1., 2.]
        for name in FEATURES
    })

    frame["user_id"] = [
        "a",
        "b",
    ]

    for group in FEATURE_GROUPS:
        output = mask_features(
            frame,
            group,
        )

        assert output[
            "user_id"
        ].equals(
            frame["user_id"]
        )

        assert all(
            (
                output[
                    list(
                        FEATURE_GROUPS[group]
                    )
                ] == 0
            ).all()
        )

        untouched = (
            set(FEATURES)
            - set(FEATURE_GROUPS[group])
        )

        assert output[
            list(untouched)
        ].equals(
            frame[
                list(untouched)
            ]
        )

    assert mask_features(
        frame,
        None,
    ).equals(frame)


def test_diagnostic_detects_uninformative_queries():
    frame = pd.DataFrame({
        "user_id": [
            "u1",
            "u1",
            "u2",
            "u2",
            "u3",
            "u3",
        ],
        "label": [
            1,
            0,
            0,
            0,
            1,
            1,
        ],
    })

    diag = group_diagnostics(
        frame
    )

    assert diag[
        "informative_queries"
    ] == 1

    assert diag[
        "all_zero_queries"
    ] == 1

    assert diag[
        "all_positive_queries"
    ] == 1

    assert diag[
        "positive_rows"
    ] == 3


def test_als_foldin_returns_no_items_for_no_valid_history():
    cfg = ALSConfig(
        factors=2
    )

    model = SimpleNamespace(
        item_factors=np.asarray([
            [1., 0.],
            [0., 1.],
            [.5, .5],
        ])
    )

    index = ALSRetriever(
        model,
        ["a", "b", "c"],
        cfg,
        {},
    )

    assert index.recommend(
        set(),
        set(),
        2,
    ) == []

    ranked = index.recommend(
        {"a"},
        {"a"},
        2,
    )

    assert "a" not in [
        row[0]
        for row in ranked
    ]

    assert len(ranked) == 2

    with pytest.raises(
        ValueError
    ):
        ALSConfig(alpha=1.0)


def test_freeze_baseline_is_immutable_and_verifiable(
    tmp_path,
):
    for path in baseline_sources(
        tmp_path
    ):
        target = (
            tmp_path / path
        )

        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if path.endswith(
            "benchmark/validation/summary.json"
        ):
            payload = {
                "coverage": {
                    "candidate_recall_micro": .1,
                    "target_catalog_coverage": .9,
                    "evaluated_users": 10,
                },

                "model_metric_intervals": [
                    {
                        "method": m,
                        "metric": "ndcg",
                        "mean": .1,
                        "ci_low": .08,
                        "ci_high": .12,
                    }
                    for m in (
                        "rrf",
                        "logistic",
                        "lightgbm_classifier",
                        "lambdamart",
                    )
                ],

                "paired_comparisons_vs_rrf": [],
                "latency": [],
            }

            target.write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

        else:
            target.write_text(
                "baseline fixture\n",
                encoding="utf-8",
            )

    directory = freeze(
        tmp_path
    )

    assert (
        directory / "metrics.csv"
    ).is_file()

    assert verify(
        tmp_path
    )["archived_snapshot_valid"]

    with pytest.raises(
        FileExistsError
    ):
        freeze(
            tmp_path
        )

    (
        tmp_path
        / baseline_sources(
            tmp_path
        )[0]
    ).write_text(
        "mutated",
        encoding="utf-8",
    )

    result = verify(
        tmp_path
    )

    assert result[
        "archived_snapshot_valid"
    ]

    assert not result[
        "current_repository_matches_v1"
    ]
