"""Build time-safe ranking features from frozen retrieval candidates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from recsys.candidates import generate_candidates, ranking_metrics
from recsys.retrieval import RetrievalIndex


FEATURES = (
    "log_item_support",
    "log_item_neighbors",
    "item_days_since_positive",
    "user_seen_count",
    "user_positive_count",
    "user_known_seed_count",
    "user_days_since_event",
    "user_days_since_positive",
    "user_has_history",
    "user_has_positive_history",
    "from_popularity",
    "from_knn",
    "popularity_reciprocal_rank",
    "knn_reciprocal_rank",
    "log_popularity_score",
    "knn_score",
    "fusion_score",
    "knn_score_x_log_user_positive",
    "popularity_score_x_log_user_seen",
)


def _days_since(
    cutoff: pd.Timestamp,
    previous: pd.Timestamp | None,
) -> float:
    """They compute recency only from timestamps before the prediction boundary."""

    if previous is None or pd.isna(previous):
        return 0.0

    seconds = (
        cutoff - pd.Timestamp(previous)
    ).total_seconds()

    if seconds < 0:
        raise ValueError(
            "Historical features contain an event after the cutoff"
        )

    return float(seconds / 86400.0)


def _relevant_event(
    row,
    dataset: str,
    modeling_manifest: dict,
) -> bool:
    """They reuse the Stage 03 label policy instead of inventing new feedback definitions."""

    if dataset == "retailrocket":

        target = modeling_manifest["feedback_policy"]

        if target == "any_event":
            return row.event_type in {
                "view",
                "addtocart",
                "transaction",
            }

        if target == "transaction_only":
            return row.event_type == "transaction"

        raise ValueError(
            f"Unsupported implicit target: {target}"
        )

    threshold = float(
        modeling_manifest["configuration"][
            "rating_positive_threshold"
        ]
    )

    return (
        row.event_type == "rating"
        and pd.notna(row.event_value)
        and float(row.event_value) >= threshold
    )


@dataclass
class QueryBatch:
    """They keep future targets outside the feature matrix and retrieval inputs."""

    features: pd.DataFrame
    query_statistics: pd.DataFrame
    targets: dict[str, set[str]]
    selected_users: int
    population_positive_users: int


def build_query_batch(
    *,
    con: duckdb.DuckDBPyConnection,
    source: Path,
    targets_path: Path,
    cutoff: pd.Timestamp,
    index: RetrievalIndex,
    dataset: str,
    modeling_manifest: dict,
    item_last_positive: dict[str, pd.Timestamp],
    max_users: int,
    max_candidates: int,
    top_k: int,
    seed: int,
) -> QueryBatch:
    """They construct a single static query per selected user at the window start."""

    if (
        max_users < 1
        or max_candidates < top_k
        or top_k < 1
    ):
        raise ValueError(
            "Require max_users >= 1 and max_candidates >= top_k >= 1"
        )

    cutoff = pd.Timestamp(cutoff)

    if cutoff.tzinfo is None:
        raise ValueError(
            "Prediction cutoff must have a timezone"
        )

    cutoff = cutoff.tz_convert("UTC")

    # They choose evaluation queries deterministically. Only query selection
    # uses future positives; neither retrieval nor features consult targets.
    population = int(
        con.execute(
            """
            SELECT COUNT(DISTINCT user_id)
            FROM read_parquet(?)
            WHERE relevance_label = 1
            """,
            [str(targets_path)],
        ).fetchone()[0]
    )

    selected = con.execute(
        """
        SELECT DISTINCT user_id
        FROM read_parquet(?)
        WHERE relevance_label = 1
        ORDER BY
            md5(CAST(user_id AS VARCHAR) || ?),
            user_id
        LIMIT ?
        """,
        [
            str(targets_path),
            f":{seed}",
            max_users,
        ],
    ).fetchall()

    users = [
        str(row[0])
        for row in selected
    ]

    if not users:
        raise ValueError(
            "No positive target users available for this window"
        )

    selected_table = pd.DataFrame({
        "user_id": users,
    })

    con.register(
        "ranking_selected_users",
        selected_table,
    )

    try:

        outcomes = con.execute(
            """
            SELECT
                e.user_id,
                e.item_id,
                MAX(
                    CASE WHEN relevance_label = 1
                    THEN 1 ELSE 0 END
                ) AS positive,
                MAX(
                    CASE WHEN relevance_label = 0
                    THEN 1 ELSE 0 END
                ) AS observed_nonrelevant
            FROM read_parquet(?) AS e
            INNER JOIN ranking_selected_users AS u
                USING (user_id)
            GROUP BY 1, 2
            """,
            [str(targets_path)],
        ).df()

        history = con.execute(
            """
            SELECT
                e.user_id,
                e.item_id,
                e.timestamp,
                e.event_type,
                e.event_value
            FROM read_parquet(?) AS e
            INNER JOIN ranking_selected_users AS u
                USING (user_id)
            WHERE e.timestamp < ?
            """,
            [
                str(source),
                cutoff.to_pydatetime(),
            ],
        ).df()

    finally:
        con.unregister(
            "ranking_selected_users"
        )

    positive_targets = defaultdict(set)
    nonrelevant_targets = defaultdict(set)

    for row in outcomes.itertuples(index=False):

        if row.positive:
            positive_targets[str(row.user_id)].add(
                str(row.item_id)
            )

        elif row.observed_nonrelevant:
            nonrelevant_targets[str(row.user_id)].add(
                str(row.item_id)
            )

    seen = defaultdict(set)
    positive = defaultdict(set)

    last_event = {}
    last_positive = {}

    # They construct historical user profiles without exposing
    # observations occurring at or after the prediction boundary.
    for row in history.itertuples(index=False):

        user = str(row.user_id)
        item = str(row.item_id)

        seen[user].add(item)

        when = pd.Timestamp(row.timestamp)

        if when >= cutoff:
            raise AssertionError(
                "A future event entered the historical feature table"
            )

        if (
            user not in last_event
            or when > last_event[user]
        ):
            last_event[user] = when

        if _relevant_event(
            row,
            dataset,
            modeling_manifest,
        ):

            positive[user].add(item)

            if (
                user not in last_positive
                or when > last_positive[user]
            ):
                last_positive[user] = when

    rows = []
    query_rows = []

    catalog = set(index.item_ids)

    for user in users:

        profile = positive[user]
        observed = seen[user]

        result = generate_candidates(
            index,
            profile,
            observed,
            index.config,
        )

        candidate_rows = (
            result.rows[:max_candidates]
        )

        listed = [
            str(candidate["item_id"])
            for candidate in candidate_rows
        ]

        target = positive_targets[user]

        hits = len(
            set(listed) & target
        )

        base = ranking_metrics(
            listed,
            target,
            top_k,
        )

        excluded = (
            observed
            if index.config.seen_policy == "all"
            else set()
        )

        query_rows.append({
            "user_id": user,
            "targets": len(target),
            "candidates": len(listed),
            "candidate_hits": hits,
            "candidate_recall": (
                hits / len(target)
            ),
            "catalog_target_count": (
                len(target & catalog)
            ),
            "target_eligible_count": (
                len(target & (catalog - excluded))
            ),
            "baseline_ndcg": base["ndcg_at_k"],
            "baseline_recall": base["recall_at_k"],
            "known_positive_seeds": (
                result.known_seed_items
            ),
        })

        # They combine user, item, collaborative and temporal
        # information without using future relevance labels as features.
        for candidate in candidate_rows:

            item = str(candidate["item_id"])
            idx = index._positions[item]

            support = float(
                index.popularity[idx]
            )

            nr_neighbors = int(
                index.neighbors.indptr[idx + 1]
                - index.neighbors.indptr[idx]
            )

            known_seed = float(
                result.known_seed_items
            )

            knn_score = float(
                candidate["knn_score"] or 0.0
            )

            pop_score = float(
                candidate["popularity_score"] or 0.0
            )

            row = {
                "user_id": user,
                "item_id": item,
                "retrieval_rank": int(
                    candidate["position"]
                ),

                # They retain supervised targets outside
                # the explicit model-feature allowlist.
                "label": int(item in target),
                "label_source": (
                    "observed_positive"
                    if item in target
                    else "observed_below_threshold"
                    if item in nonrelevant_targets[user]
                    else "unobserved_proxy"
                ),

                "log_item_support": float(
                    np.log1p(support)
                ),
                "log_item_neighbors": float(
                    np.log1p(nr_neighbors)
                ),
                "item_days_since_positive": (
                    _days_since(
                        cutoff,
                        item_last_positive.get(item),
                    )
                ),

                "user_seen_count": float(
                    len(observed)
                ),
                "user_positive_count": float(
                    len(profile)
                ),
                "user_known_seed_count": (
                    known_seed
                ),

                "user_days_since_event": (
                    _days_since(
                        cutoff,
                        last_event.get(user),
                    )
                ),
                "user_days_since_positive": (
                    _days_since(
                        cutoff,
                        last_positive.get(user),
                    )
                ),

                "user_has_history": float(
                    bool(observed)
                ),
                "user_has_positive_history": float(
                    bool(profile)
                ),

                "from_popularity": float(
                    bool(candidate["from_popularity"])
                ),
                "from_knn": float(
                    bool(candidate["from_knn"])
                ),

                "popularity_reciprocal_rank": (
                    1.0 / (
                        1 + candidate["popularity_rank"]
                    )
                    if candidate["popularity_rank"] is not None
                    else 0.0
                ),

                "knn_reciprocal_rank": (
                    1.0 / (
                        1 + candidate["knn_rank"]
                    )
                    if candidate["knn_rank"] is not None
                    else 0.0
                ),

                "log_popularity_score": float(
                    np.log1p(pop_score)
                ),
                "knn_score": knn_score,
                "fusion_score": float(
                    candidate["fusion_score"]
                ),

                "knn_score_x_log_user_positive": float(
                    knn_score * np.log1p(len(profile))
                ),
                "popularity_score_x_log_user_seen": float(
                    np.log1p(pop_score)
                    * np.log1p(len(observed))
                ),
            }

            rows.append(row)

    features = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "item_id",
            "retrieval_rank",
            "label",
            "label_source",
            *FEATURES,
        ],
    )

    if not features.empty:

        feature_values = (
            features[list(FEATURES)]
            .to_numpy(dtype=float)
        )

        if not np.isfinite(
            feature_values
        ).all():
            raise ValueError(
                "Ranking features must contain only finite values"
            )

        if features.duplicated(
            ["user_id", "item_id"]
        ).any():
            raise AssertionError(
                "A candidate was duplicated within a query"
            )

    return QueryBatch(
        features,
        pd.DataFrame(query_rows),
        dict(positive_targets),
        len(users),
        population,
    )
