"""Perform true feature ablations by retraining, never by masking only at inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.features import FEATURES


FEATURE_GROUPS = {
    "user_history": (
        "user_seen_count",
        "user_positive_count",
        "user_known_seed_count",
        "user_days_since_event",
        "user_days_since_positive",
        "user_has_history",
        "user_has_positive_history",
    ),
    "item_history": (
        "log_item_support",
        "log_item_neighbors",
        "item_days_since_positive",
    ),
    "retrieval_signals": (
        "from_popularity",
        "from_knn",
        "popularity_reciprocal_rank",
        "knn_reciprocal_rank",
        "log_popularity_score",
        "knn_score",
        "fusion_score",
    ),
    "feature_interactions": (
        "knn_score_x_log_user_positive",
        "popularity_score_x_log_user_seen",
    ),
}


def assert_feature_partition() -> None:
    """They require each of the 19 features to belong to exactly one group."""
    flattened = [
        name
        for group in FEATURE_GROUPS.values()
        for name in group
    ]

    if (
        len(flattened) != len(set(flattened))
        or set(flattened) != set(FEATURES)
    ):
        raise AssertionError(
            "Ablation groups must partition the saved feature schema"
        )


def mask_features(
    frame: pd.DataFrame,
    omit_group: str | None,
) -> pd.DataFrame:
    """They zero the same group in BOTH train and validation before model fitting."""
    assert_feature_partition()

    if omit_group not in (None, *FEATURE_GROUPS):
        raise ValueError(
            f"Unknown feature group: {omit_group}"
        )

    out = frame.copy()

    if omit_group is not None:
        out.loc[
            :,
            list(FEATURE_GROUPS[omit_group]),
        ] = 0.0

    values = out[
        list(FEATURES)
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Masked features contain nonfinite values"
        )

    return out


def group_diagnostics(
    frame: pd.DataFrame,
) -> dict:
    """They count informative, all-zero, and all-positive retrieval groups."""
    if frame.empty:
        return {
            "queries": 0,
            "candidate_rows": 0,
            "positive_rows": 0,
            "nonpositive_rows": 0,
            "unobserved_proxy_rows": 0,
            "observed_below_threshold_rows": 0,
            "informative_queries": 0,
            "all_zero_queries": 0,
            "all_positive_queries": 0,
            "positive_share": None,
            "p50_candidates": None,
            "p95_candidates": None,
        }

    groups = (
        frame.groupby(
            "user_id",
            sort=False,
        )["label"]
        .agg(["size", "sum"])
    )

    if not frame.label.isin([0, 1]).all():
        raise ValueError(
            "Binary labels required for ranking diagnostics"
        )

    positive = int(
        frame.label.sum()
    )

    return {
        "queries": int(len(groups)),
        "candidate_rows": int(len(frame)),
        "positive_rows": positive,
        "nonpositive_rows": int(len(frame) - positive),

        "unobserved_proxy_rows": (
            int(
                frame.label_source
                .eq("unobserved_proxy")
                .sum()
            )
            if "label_source" in frame
            else None
        ),

        "observed_below_threshold_rows": (
            int(
                frame.label_source
                .eq("observed_below_threshold")
                .sum()
            )
            if "label_source" in frame
            else None
        ),

        "informative_queries": int(
            (
                (groups["sum"] > 0)
                & (groups["sum"] < groups["size"])
            ).sum()
        ),

        "all_zero_queries": int(
            (groups["sum"] == 0).sum()
        ),

        "all_positive_queries": int(
            (
                groups["sum"] == groups["size"]
            ).sum()
        ),

        "positive_share": float(
            positive / len(frame)
        ),

        "p50_candidates": float(
            groups["size"].quantile(.5)
        ),

        "p95_candidates": float(
            groups["size"].quantile(.95)
        ),
    }
