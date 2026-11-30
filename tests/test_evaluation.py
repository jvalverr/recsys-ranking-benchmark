"""They test ranking evaluation and statistical comparisons with transparent fixtures."""

import numpy as np
import pandas as pd
import pytest

from recsys.evaluation import (
    METHODS,
    evaluate_rankings,
    topk_metrics,
)

from recsys.experiments import (
    ExperimentConfig,
    _holm_adjust,
    annotate_segments,
    segmented_results,
    statistical_comparison,
    measure_reranking_latency,
)


def sample():
    """They keep cold users and non-retrievable targets in the common cohort."""

    scores = pd.DataFrame(
        [
            ("u1", "a", 1, .2, .1, 1.0),
            ("u1", "b", 2, .8, .9, 0.0),
            ("u2", "a", 1, .7, .8, 0.5),
            ("u2", "c", 2, .1, .1, 0.9),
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

    stats = pd.DataFrame(
        [
            ("u1", 1, 2, 1, 1, 1),
            ("u2", 2, 2, .5, 1, 1),
            ("u3", 1, 0, 0, 0, 0),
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

    targets = {
        "u1": {"b"},
        "u2": {"a", "z"},
        "u3": {"z"},
    }

    return scores, stats, targets


def test_metric_definition_and_bounds():
    """They verify top-K denominators and ranking-quality bounds."""

    out = topk_metrics(
        ["a", "b"],
        {"a", "c"},
        2,
    )

    assert out["observed_precision"] == .5
    assert out["recall"] == .5
    assert out["map"] == .5

    assert out["ndcg"] == pytest.approx(
        1 / (
            1 + 1 / np.log2(3)
        )
    )

    assert all(
        v == 0
        for v in topk_metrics(
            [],
            {"a"},
            5,
        ).values()
    )


def test_duplicate_candidates_rejected():
    """They prevent duplicated items from inflating ranking metrics."""

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        topk_metrics(
            ["a", "a"],
            {"a"},
            2,
        )

    scores, stats, targets = sample()

    scores.loc[1, "item_id"] = "a"

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):
        evaluate_rankings(
            scores,
            stats,
            targets,
            k=2,
            catalog_size=3,
        )


def test_evaluation_keeps_zero_candidate_user():
    """They preserve cold or ineligible users in macro-averaged evaluation."""

    scores, stats, targets = sample()

    per_user, top, summary = (
        evaluate_rankings(
            scores,
            stats,
            targets,
            k=2,
            catalog_size=3,
        )
    )

    assert len(per_user) == 3

    results = per_user.set_index(
        "user_id"
    )

    assert results.loc[
        "u3",
        "rrf_ndcg_at_k",
    ] == 0

    assert results.loc[
        "u1",
        "logistic_ndcg_at_k",
    ] == 1

    assert summary[
        "candidate_recall_micro"
    ] == pytest.approx(2 / 4)

    assert summary[
        "target_catalog_coverage"
    ] == pytest.approx(2 / 4)

    assert summary[
        "user_coverage"
    ] == pytest.approx(2 / 3)

    assert summary[
        "catalog_coverage_at_k"
    ]["rrf"] == 3 / 3

    assert top[
        "observed_positive_hit"
    ].any()


def test_candidate_recall_mismatch_is_blocking():
    """They reject inconsistent retrieval statistics before model comparison."""

    scores, stats, targets = sample()

    stats.loc[
        0,
        "candidate_recall",
    ] = .5

    with pytest.raises(
        ValueError,
        match="recall mismatch",
    ):
        evaluate_rankings(
            scores,
            stats,
            targets,
            k=2,
            catalog_size=3,
        )


def test_bootstrap_paired_reproducible_and_holm_adjusted():
    """They verify deterministic paired inference and multiplicity adjustment."""

    scores, stats, targets = sample()

    per_user, _, _ = evaluate_rankings(
        scores,
        stats,
        targets,
        k=2,
        catalog_size=3,
    )

    config = ExperimentConfig(
        k=2,
        bootstrap_replicates=300,
        permutation_replicates=500,
        seed=9,
    )

    one, comparison = statistical_comparison(
        per_user,
        config,
    )

    two, comparison_again = (
        statistical_comparison(
            per_user,
            config,
        )
    )

    pd.testing.assert_frame_equal(
        one,
        two,
    )

    pd.testing.assert_frame_equal(
        comparison,
        comparison_again,
    )

    assert len(one) == (
        len(METHODS) * 4
    )

    assert (
        comparison["p_value_holm"]
        >= comparison["p_value_signflip"]
    ).all()

    assert _holm_adjust(
        [.01, .02, .04]
    ) == pytest.approx(
        [.03, .04, .04]
    )


def test_train_only_segment_membership():
    """They verify that evaluation segments use training availability rather than future events."""

    scores, stats, targets = sample()

    per_user, _, _ = evaluate_rankings(
        scores,
        stats,
        targets,
        k=2,
        catalog_size=3,
    )

    history = pd.DataFrame({
        "user_id": [
            "u1",
            "u2",
        ],
        "train_events": [
            2,
            11,
        ],
        "train_positive_events": [
            0,
            3,
        ],
    })

    annotated = annotate_segments(
        per_user,
        history,
    )

    segments = annotated.set_index(
        "user_id"
    )

    assert segments.loc[
        "u3",
        "activity_segment",
    ] == "new_user"

    assert segments.loc[
        "u1",
        "personalization_segment",
    ] == "no_positive_train_history"

    assert segments.loc[
        "u2",
        "activity_segment",
    ] == "10+_events"

    assert not segmented_results(
        annotated,
        min_users=5,
    ).shape[0]

    assert len(
        segmented_results(
            annotated,
            min_users=1,
        )
    ) > 0


def test_latency_scope_is_reranking_only():
    """They verify repeated per-query timing for baseline and learned ranking."""

    class FakeEstimator:

        def predict(self, x):
            return np.asarray(
                x["f"]
            )

        def predict_proba(self, x):
            value = np.asarray(
                x["f"]
            )

            return np.column_stack([
                1 - value,
                value,
            ])

    class FakeModels:

        estimators = {
            "logistic": FakeEstimator(),
            "lightgbm_classifier": FakeEstimator(),
            "lambdamart": FakeEstimator(),
        }

    config = ExperimentConfig(
        latency_queries=2,
        latency_repeats=2,
        latency_warmups=0,
    )

    frame = pd.DataFrame({
        "user_id": [
            "a",
            "a",
            "b",
        ],
        "item_id": [
            "i1",
            "i2",
            "i3",
        ],
        "retrieval_rank": [
            1,
            2,
            1,
        ],
        "f": [
            .3,
            .5,
            .8,
        ],
    })

    measured = measure_reranking_latency(
        FakeModels(),
        frame,
        config,
        ("f",),
    )

    assert measured[
        "calls"
    ].tolist() == [
        4,
        4,
        4,
        4,
    ]

    assert measured[
        "p95_ms"
    ].ge(
        measured["p50_ms"]
    ).all()
