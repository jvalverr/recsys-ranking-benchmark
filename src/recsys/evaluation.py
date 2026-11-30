"""Evaluate saved recommendation rankings against observed-positive held-out targets.

They keep evaluation labels separate from the saved inference artifact, and
report top-K metrics as observational proxies rather than online outcomes.
"""

from __future__ import annotations

from math import log2

import numpy as np
import pandas as pd


METHODS = (
    "rrf",
    "logistic",
    "lightgbm_classifier",
    "lambdamart",
)

METRICS = (
    "observed_precision",
    "recall",
    "map",
    "ndcg",
)

REQUIRED_SCORES = {
    "user_id",
    "item_id",
    "retrieval_rank",
    *METHODS[1:],
}

REQUIRED_QUERIES = {
    "user_id",
    "targets",
    "candidates",
    "candidate_recall",
    "catalog_target_count",
    "target_eligible_count",
}


def topk_metrics(
    items: list[str],
    relevant: set[str],
    k: int,
) -> dict[str, float]:
    """They compute binary observed-hit metrics with fixed-K denominators."""

    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")

    if not relevant:
        raise ValueError(
            "Evaluation queries require observed-positive targets"
        )

    if len(items) != len(set(items)):
        raise ValueError(
            "Duplicate item IDs invalidate ranking metrics"
        )

    hits = 0
    ap = 0.0
    dcg = 0.0

    for rank, item in enumerate(items[:k], start=1):
        if item in relevant:
            hits += 1
            ap += hits / rank
            dcg += 1.0 / log2(rank + 1)

    ideal = sum(
        1.0 / log2(rank + 1)
        for rank in range(
            1,
            min(k, len(relevant)) + 1,
        )
    )

    return {
        "observed_precision": hits / k,
        "recall": hits / len(relevant),
        "map": ap / min(k, len(relevant)),
        "ndcg": dcg / ideal,
    }


def evaluate_rankings(
    scores: pd.DataFrame,
    queries: pd.DataFrame,
    targets: dict[str, set[str]],
    *,
    k: int,
    catalog_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """They recompute all models' metrics using identical queries and candidates."""

    if not REQUIRED_SCORES.issubset(scores.columns):
        raise ValueError(
            "Missing scored columns: "
            f"{sorted(REQUIRED_SCORES - set(scores))}"
        )

    if not REQUIRED_QUERIES.issubset(queries.columns):
        raise ValueError(
            "Missing query columns: "
            f"{sorted(REQUIRED_QUERIES - set(queries))}"
        )

    if queries.empty or catalog_size < 1:
        raise ValueError(
            "Evaluation requires queries and a positive catalog size"
        )

    if (
        queries["user_id"].isna().any()
        or queries["user_id"].duplicated().any()
    ):
        raise ValueError(
            "Query IDs must be non-null and unique"
        )

    if scores[
        ["user_id", "item_id", "retrieval_rank"]
    ].isna().any().any():
        raise ValueError(
            "Scored candidates require complete identities and positions"
        )

    if scores.duplicated(
        ["user_id", "item_id"]
    ).any():
        raise ValueError(
            "Duplicate candidate IDs within a user query"
        )

    if scores.duplicated(
        ["user_id", "retrieval_rank"]
    ).any():
        raise ValueError(
            "Duplicate retrieval positions within a user query"
        )

    if not scores.empty:
        if not np.isfinite(
            scores[
                list(METHODS[1:])
            ].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Model scores must be finite"
            )

        if (
            scores["retrieval_rank"] < 1
        ).any():
            raise ValueError(
                "Retrieval ranks must start at one"
            )

    query_ids = set(
        queries["user_id"].astype(str)
    )

    if (
        set(scores["user_id"].astype(str))
        - query_ids
    ):
        raise ValueError(
            "Candidate artifact contains users outside the saved cohort"
        )

    if set(targets) != query_ids:
        raise ValueError(
            "Held-out target users must match the saved query cohort"
        )

    grouped = {
        str(user): group
        for user, group in scores.groupby(
            "user_id",
            sort=False,
        )
    }

    per_user: list[dict] = []
    topk: list[dict] = []

    unique_recommended = {
        method: set()
        for method in METHODS
    }

    for query in queries.itertuples(index=False):
        user_id = str(query.user_id)
        relevant = targets[user_id]

        frame = grouped.get(
            user_id,
            scores.iloc[:0],
        )

        # They independently verify candidate and target
        # counts before trusting any saved ranking metrics.
        if (
            not relevant
            or int(query.targets) != len(relevant)
        ):
            raise ValueError(
                f"Inconsistent target count for user {user_id}"
            )

        if int(query.candidates) != len(frame):
            raise ValueError(
                f"Inconsistent candidate count for user {user_id}"
            )

        recovered = len(
            set(frame["item_id"].astype(str))
            & relevant
        )

        if not np.isclose(
            recovered / len(relevant),
            float(query.candidate_recall),
            atol=1e-12,
        ):
            raise ValueError(
                f"Candidate recall mismatch for user {user_id}"
            )

        row = {
            "user_id": user_id,
            "targets": len(relevant),
            "candidates": len(frame),
            "candidate_hits": recovered,
            "candidate_recall": (
                recovered / len(relevant)
            ),
            "catalog_target_count": int(
                query.catalog_target_count
            ),
            "target_eligible_count": int(
                query.target_eligible_count
            ),
        }

        if not (
            0
            <= row["target_eligible_count"]
            <= row["catalog_target_count"]
            <= len(relevant)
        ):
            raise ValueError(
                f"Invalid catalog eligibility statistics for user {user_id}"
            )

        # They evaluate every model on the same user,
        # candidate set, relevance targets, and top-K cutoff.
        for method in METHODS:

            if method == "rrf":
                ranked = frame.sort_values(
                    [
                        "retrieval_rank",
                        "item_id",
                    ],
                    kind="mergesort",
                )

            else:
                ranked = frame.sort_values(
                    [
                        method,
                        "item_id",
                    ],
                    ascending=[
                        False,
                        True,
                    ],
                    kind="mergesort",
                )

            items = (
                ranked["item_id"]
                .astype(str)
                .tolist()
            )

            for metric, value in topk_metrics(
                items,
                relevant,
                k,
            ).items():

                row[
                    f"{method}_{metric}_at_k"
                ] = value

            # They retain top-K outputs for independent
            # auditing, including observed-positive hits.
            # These labels remain exclusively in evaluation.
            for position, item in enumerate(
                items[:k],
                start=1,
            ):

                unique_recommended[method].add(
                    item
                )

                topk.append({
                    "user_id": user_id,
                    "method": method,
                    "rank": position,
                    "item_id": item,
                    "observed_positive_hit": (
                        item in relevant
                    ),
                })

        per_user.append(row)

    user_frame = pd.DataFrame(per_user)

    top_frame = pd.DataFrame(
        topk,
        columns=[
            "user_id",
            "method",
            "rank",
            "item_id",
            "observed_positive_hit",
        ],
    )

    # They distinguish micro candidate recall, user
    # coverage, catalog availability, and catalog diversity.
    summary = {
        "evaluated_users": len(user_frame),

        "users_with_any_candidates": int(
            (
                user_frame["candidates"] > 0
            ).sum()
        ),

        "users_with_full_top_k": int(
            (
                user_frame["candidates"] >= k
            ).sum()
        ),

        "observed_positive_targets": int(
            user_frame["targets"].sum()
        ),

        "retrieved_positive_targets": int(
            user_frame["candidate_hits"].sum()
        ),

        "candidate_recall_micro": float(
            user_frame["candidate_hits"].sum()
            / user_frame["targets"].sum()
        ),

        "target_catalog_coverage": float(
            user_frame["catalog_target_count"].sum()
            / user_frame["targets"].sum()
        ),

        "target_eligible_coverage": float(
            user_frame["target_eligible_count"].sum()
            / user_frame["targets"].sum()
        ),

        "user_coverage": float(
            (
                user_frame["candidates"] > 0
            ).mean()
        ),

        "full_top_k_user_coverage": float(
            (
                user_frame["candidates"] >= k
            ).mean()
        ),

        "catalog_size": int(catalog_size),

        "catalog_coverage_at_k": {
            method: (
                len(unique_recommended[method])
                / catalog_size
            )
            for method in METHODS
        },
    }

    return user_frame, top_frame, summary
