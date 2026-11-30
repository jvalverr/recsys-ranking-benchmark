"""Verify ranking groups, feature contracts, and out-of-time candidate construction."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from recsys.features import (
    FEATURES,
    _days_since,
    build_query_batch,
)

from recsys.ranking import (
    RankingConfig,
    RankingModels,
    informative_training_groups,
    evaluate_models,
)

from recsys.retrieval import (
    RetrievalConfig,
    RetrievalIndex,
)


def synthetic_ranking_rows(
    n_users: int = 12,
) -> pd.DataFrame:
    """They produce small groups with one observed positive per query."""

    records = []

    for u in range(n_users):

        for rank in range(1, 5):

            row = {
                name: float(
                    (u + rank + i) % 9
                ) / 9
                for i, name in enumerate(FEATURES)
            }

            row.update(
                user_id=f"u{u}",
                item_id=f"i{rank}",
                retrieval_rank=rank,
                label=int(
                    rank == (u % 4) + 1
                ),
                label_source="unobserved_proxy",
            )

            records.append(row)

    return pd.DataFrame(records)


def small_config() -> RankingConfig:
    """They keep model tests computationally inexpensive and deterministic."""

    return RankingConfig(
        min_informative_groups=4,
        n_estimators=12,
        min_child_samples=2,
        n_jobs=1,
        top_k=3,
    )


def test_informative_groups_are_contiguous_and_complete():
    """They verify the exact group-length contract required by LambdaMART."""

    data = synthetic_ranking_rows()

    data.loc[
        data.user_id == "u0",
        "label",
    ] = 0

    retained, group, counts = (
        informative_training_groups(
            data
        )
    )

    assert counts["informative_groups"] == 11
    assert counts["excluded_groups"] == 1

    assert group.sum() == len(retained)

    assert (group == 4).all()

    assert (
        retained.groupby(
            "user_id",
            sort=False,
        )
        .size()
        .tolist()
        == group.tolist()
    )


def test_models_fit_score_and_reload(tmp_path):
    """They verify reproducible pointwise probabilities and LambdaMART scores."""

    rows = synthetic_ranking_rows()

    models, stats = RankingModels.fit(
        rows,
        small_config(),
    )

    pred = models.scores(rows)

    assert list(pred.columns) == [
        "logistic",
        "lightgbm_classifier",
        "lambdamart",
    ]

    assert pred.shape == (
        len(rows),
        3,
    )

    assert np.isfinite(
        pred.to_numpy()
    ).all()

    models.save(
        tmp_path,
        stats,
    )

    restored = RankingModels.load(
        tmp_path
    )

    np.testing.assert_allclose(
        pred.to_numpy(),
        restored.scores(rows).to_numpy(),
    )


def test_ranking_uses_feature_allowlist_not_future_labels():
    """They ensure that targets and IDs never become estimator inputs."""

    rows = synthetic_ranking_rows()

    models, _ = RankingModels.fit(
        rows,
        small_config(),
    )

    before = models.scores(rows)

    changed = rows.copy()

    changed["label"] = (
        1 - changed["label"]
    )

    changed["label_source"] = (
        "observed_positive"
    )

    changed["user_id"] = (
        "anonymized"
    )

    pd.testing.assert_frame_equal(
        before,
        models.scores(changed),
    )


def test_time_recency_rejects_future_observations():
    """They reject features whose timestamps exceed the prediction boundary."""

    cutoff = pd.Timestamp(
        "2024-02-05",
        tz="UTC",
    )

    assert _days_since(
        cutoff,
        pd.Timestamp(
            "2024-02-03",
            tz="UTC",
        ),
    ) == 2

    with pytest.raises(
        ValueError,
        match="after the cutoff",
    ):

        _days_since(
            cutoff,
            pd.Timestamp(
                "2024-02-06",
                tz="UTC",
            ),
        )


def test_ranker_requires_actual_retrieved_positive():
    """They do not inject held-out target items to manufacture informative groups."""

    data = synthetic_ranking_rows()

    data["label"] = 0

    with pytest.raises(
        ValueError,
        match="No informative",
    ):

        RankingModels.fit(
            data,
            small_config(),
        )


def test_query_scoring_includes_zero_candidate_users():
    """They count queries with no candidates as zero ranking quality, not as exclusions."""

    models, _ = RankingModels.fit(
        synthetic_ranking_rows(),
        small_config(),
    )

    features = (
        synthetic_ranking_rows(1)
        .iloc[:2]
        .copy()
    )

    features["user_id"] = "u1"

    features["item_id"] = [
        "a",
        "b",
    ]

    # They construct one query with candidates and one
    # query with no available recommendations.
    batch = type(
        "TestBatch",
        (),
        {
            "features": features,

            "query_statistics": pd.DataFrame([
                {
                    "user_id": "u1",
                    "targets": 1,
                    "candidates": 2,
                    "candidate_hits": 1,
                    "candidate_recall": 1.0,
                    "catalog_target_count": 1,
                    "target_eligible_count": 1,
                },
                {
                    "user_id": "u2",
                    "targets": 1,
                    "candidates": 0,
                    "candidate_hits": 0,
                    "candidate_recall": 0.0,
                    "catalog_target_count": 0,
                    "target_eligible_count": 0,
                },
            ]),

            "targets": {
                "u1": {"a"},
                "u2": {"z"},
            },

            "selected_users": 2,
            "population_positive_users": 2,
        },
    )()

    report, details, scored = (
        evaluate_models(
            batch,
            models,
        )
    )

    assert report["selected_users"] == 2

    assert (
        report["users_with_candidates"]
        == 1
    )

    assert float(
        details.loc[
            details.user_id == "u2",
            "rrf_ndcg_at_k",
        ].iloc[0]
    ) == 0.0

    assert "label" not in scored.columns
    assert "label_source" not in scored.columns


def test_future_outcomes_do_not_change_candidate_features(
    tmp_path,
):
    """They change future outcomes while keeping selected users and pre-cutoff features fixed."""

    history = pd.DataFrame(
        [
            ("u1", "a", "2024-01-01", 5),
            ("u1", "b", "2024-01-02", 5),
            ("u2", "a", "2024-01-01", 5),
            ("u2", "c", "2024-01-02", 5),
            ("u3", "b", "2024-01-02", 5),
            ("u3", "c", "2024-01-03", 5),
        ],
        columns=[
            "user_id",
            "item_id",
            "timestamp",
            "event_value",
        ],
    )

    history["timestamp"] = pd.to_datetime(
        history["timestamp"],
        utc=True,
    )

    history["event_type"] = "rating"

    source = (
        tmp_path / "events.parquet"
    )

    history.to_parquet(
        source,
        index=False,
    )

    pairs = history.rename(
        columns={
            "timestamp": "last_event",
        }
    )[
        [
            "user_id",
            "item_id",
            "last_event",
        ]
    ]

    config = RetrievalConfig(
        topk_neighbors=5,
        min_common_users=1,
        shrinkage=0.0,
        candidate_knn=3,
        candidate_popularity=3,
        final_k=2,
        max_pair_contributions=100,
        seen_policy="none",
    )

    index = RetrievalIndex.fit(
        pairs,
        config,
    )

    modeling = {
        "feedback_policy": (
            "explicit_rating_ge_4"
        ),
        "configuration": {
            "rating_positive_threshold": 4.0,
        },
    }

    original = pd.DataFrame(
        [
            ("u1", "c", 1),
            ("u2", "b", 1),
        ],
        columns=[
            "user_id",
            "item_id",
            "relevance_label",
        ],
    )

    modified = pd.DataFrame(
        [
            ("u1", "a", 1),
            ("u2", "a", 1),
        ],
        columns=[
            "user_id",
            "item_id",
            "relevance_label",
        ],
    )

    original.to_parquet(
        tmp_path / "target1.parquet",
        index=False,
    )

    modified.to_parquet(
        tmp_path / "target2.parquet",
        index=False,
    )

    last = (
        history.groupby("item_id")["timestamp"]
        .max()
        .to_dict()
    )

    with duckdb.connect(":memory:") as con:

        args = {
            "con": con,
            "source": source,
            "cutoff": pd.Timestamp(
                "2024-01-04",
                tz="UTC",
            ),
            "index": index,
            "dataset": "movielens-1m",
            "modeling_manifest": modeling,
            "item_last_positive": last,
            "max_users": 2,
            "max_candidates": 4,
            "top_k": 2,
            "seed": 42,
        }

        first = build_query_batch(
            targets_path=(
                tmp_path / "target1.parquet"
            ),
            **args,
        )

        second = build_query_batch(
            targets_path=(
                tmp_path / "target2.parquet"
            ),
            **args,
        )

    compare_cols = [
        "user_id",
        "item_id",
        "retrieval_rank",
        *FEATURES,
    ]

    # They verify that the inputs to retrieval and ranking
    # are invariant when only future outcomes change.
    pd.testing.assert_frame_equal(
        first.features[compare_cols],
        second.features[compare_cols],
    )

    assert first.targets != second.targets

    assert not first.features.empty
