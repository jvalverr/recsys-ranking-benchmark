"""Compare candidate sources under a fixed historical window and user cohort."""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import exp, log2, log
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OptimizationConfig:
    pool_sizes: tuple[int, ...] = (100, 200, 500, 1000)
    max_users: int = 1000
    max_rerank_users: int = 200
    seed: int = 42
    top_k: int = 10
    recency_half_life_days: float = 45.0
    paired_bootstrap_replicates: int = 1000
    min_segment_users: int = 30

    def __post_init__(self) -> None:
        sizes = tuple(self.pool_sizes)
        if not sizes or any(not isinstance(n, int) or n < self.top_k for n in sizes):
            raise ValueError("Each candidate budget must be an integer >= top_k")
        if sorted(set(sizes)) != list(sizes):
            raise ValueError("Candidate budgets must be strictly increasing")
        if any(getattr(self, x) < 1 for x in (
            "max_users", "max_rerank_users", "top_k",
            "paired_bootstrap_replicates", "min_segment_users"
        )):
            raise ValueError("Experiment counts must be positive")
        if not np.isfinite(self.recency_half_life_days) or self.recency_half_life_days <= 0:
            raise ValueError("recency_half_life_days must be positive and finite")
        object.__setattr__(self, "pool_sizes", sizes)


def load_optimization_config(
    path: Path,
) -> tuple[OptimizationConfig, dict, dict, dict]:
    """They reject unknown experiment keys and preserve optional ALS/ablation controls."""
    with Path(path).open("rb") as stream:
        raw = tomllib.load(stream)

    section = raw.get("optimization", {})
    unknown = set(section) - {
        f.name for f in fields(OptimizationConfig)
    }

    if unknown:
        raise ValueError(
            f"Unknown optimization options: {sorted(unknown)}"
        )

    return (
        OptimizationConfig(**section),
        raw.get("als", {}),
        raw.get("ablations", {}),
        raw.get("hyperparameters", {}),
    )


def fuse_rankings(
    ranking_lists: dict[str, list[tuple[str, float]]],
    constant: int = 60,
) -> list[str]:
    """They fuse complete fixed-depth lists; pool-size prefixes remain nested."""
    if constant < 1:
        raise ValueError("RRF constant must be positive")

    scores: dict[str, float] = {}

    for source, ranking in ranking_lists.items():
        if len({str(item) for item, _ in ranking}) != len(ranking):
            raise ValueError(
                f"Duplicate item returned by retrieval source: {source}"
            )

        for rank, (item, _) in enumerate(ranking, start=1):
            item = str(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (
                constant + rank
            )

    return sorted(
        scores,
        key=lambda item: (-scores[item], item),
    )


def recent_popularity(
    item_support: dict[str, int],
    last_positive: dict[str, pd.Timestamp],
    train_end: pd.Timestamp,
    half_life_days: float,
    limit: int,
    seen: set[str],
) -> list[tuple[str, float]]:
    """They rank ONLY train-known items using positive support and train-only recency."""
    cutoff = pd.Timestamp(train_end)

    if cutoff.tzinfo is None:
        raise ValueError(
            "Training boundary must be timezone-aware"
        )

    rows = []

    for item, support in item_support.items():
        if item in seen or support <= 0:
            continue

        when = last_positive.get(item)
        if when is None:
            continue

        days = (
            cutoff - pd.Timestamp(when)
        ).total_seconds() / 86400.0

        if days < 0:
            raise ValueError(
                "Item recency used interactions after the fit boundary"
            )

        score = float(support) * exp(
            -log(2.0) * days / half_life_days
        )

        rows.append((str(item), score))

    rows.sort(key=lambda row: (-row[1], row[0]))
    return rows[:limit]


def candidate_variants(
    popularity: list[tuple[str, float]],
    knn: list[tuple[str, float]],
    recent: list[tuple[str, float]],
    constant: int,
    als: list[tuple[str, float]] | None = None,
) -> dict[str, list[str]]:
    """They compare independent sources and rank fusion using one fixed retrieval depth."""
    sources = {
        "popularity": popularity,
        "knn": knn,
        "recent_popularity": recent,
    }

    variants = {
        name: [str(item) for item, _ in ranks]
        for name, ranks in sources.items()
    }

    variants["rrf_deep"] = fuse_rankings(
        {"popularity": popularity, "knn": knn},
        constant,
    )

    variants["rrf_recent"] = fuse_rankings(
        sources,
        constant,
    )

    if als is not None:
        variants["als"] = [
            str(item) for item, _ in als
        ]

        variants["rrf_als"] = fuse_rankings(
            {
                "popularity": popularity,
                "knn": knn,
                "als": als,
            },
            constant,
        )

        variants["rrf_recent_als"] = fuse_rankings(
            {**sources, "als": als},
            constant,
        )

    for variant, items in variants.items():
        if len(items) != len(set(items)):
            raise AssertionError(
                f"Nonunique candidate list: {variant}"
            )

    return variants


def observed_metrics(
    items: list[str],
    relevant: set[str],
    top_k: int,
) -> dict[str, float]:
    """They calculate observed-hit ranking metrics without interpreting missing events as dislikes."""
    if (
        not relevant
        or top_k < 1
        or len(items) != len(set(items))
    ):
        raise ValueError(
            "Require nonempty targets, unique items and positive K"
        )

    hits = 0
    ap = 0.0
    dcg = 0.0

    for rank, item in enumerate(items[:top_k], start=1):
        if item in relevant:
            hits += 1
            ap += hits / rank
            dcg += 1.0 / np.log2(rank + 1)

    ideal = sum(
        1.0 / np.log2(i + 1)
        for i in range(
            1,
            min(top_k, len(relevant)) + 1,
        )
    )

    return {
        "ndcg_at_k": float(dcg / ideal),
        "recall_at_k": hits / len(relevant),
        "map_at_k": ap / min(top_k, len(relevant)),
        "observed_precision_at_k": hits / top_k,
    }


def oracle_ndcg(
    recovered: int,
    total_positive: int,
    top_k: int,
) -> float:
    """They calculate a label-derived upper bound, NEVER a deployable ranking score."""
    if not (
        0 <= recovered <= total_positive
        and total_positive >= 1
    ):
        raise ValueError(
            "Invalid oracle target counts"
        )

    ideal = sum(
        1.0 / log2(r + 1)
        for r in range(
            1,
            min(top_k, total_positive) + 1,
        )
    )

    available = sum(
        1.0 / log2(r + 1)
        for r in range(
            1,
            min(top_k, recovered) + 1,
        )
    )

    return available / ideal


def evaluate_prefixes(
    user_id: str,
    rankings: dict[str, list[str]],
    targets: set[str],
    sizes: tuple[int, ...],
    top_k: int,
    *,
    trained_user: bool,
    positive_history_count: int,
    catalog: set[str],
    seen: set[str],
    seen_policy: str,
    generation_ms: dict[str, float] | None = None,
) -> list[dict]:
    """They use a shared target denominator and preserve zero-candidate queries."""
    blocked = seen if seen_policy == "all" else set()
    eligible = targets & (catalog - blocked)
    out = []

    for method, ranking in rankings.items():
        if any(item in blocked for item in ranking):
            raise AssertionError(
                "Retriever returned items excluded by the seen policy"
            )

        for size in sizes:
            prefix = ranking[:size]
            recovered = len(set(prefix) & targets)

            metrics = observed_metrics(
                prefix,
                targets,
                top_k,
            )

            out.append({
                "user_id": str(user_id),
                "method": method,
                "pool_size": size,
                "candidates": len(prefix),
                "positive_targets": len(targets),
                "candidate_hits": recovered,
                "candidate_recall": recovered / len(targets),
                "oracle_ndcg_at_k": oracle_ndcg(
                    recovered,
                    len(targets),
                    top_k,
                ),
                "catalog_targets": len(targets & catalog),
                "eligible_targets": len(eligible),
                "trained_user": bool(trained_user),
                "has_positive_history": bool(
                    positive_history_count
                ),
                "full_depth_generation_ms": (
                    generation_ms or {}
                ).get(method, float("nan")),
                **metrics,
            })

    return out


def paired_delta_ci(
    values: pd.DataFrame,
    baseline: str,
    challenger: str,
    metric: str,
    pool_size: int,
    repetitions: int,
    seed: int,
) -> dict:
    """They resample paired users; intervals are descriptive after exploratory model selection."""
    part = values.loc[
        values.pool_size.eq(pool_size)
        & values.method.isin([baseline, challenger])
    ]

    matrix = part.pivot(
        index="user_id",
        columns="method",
        values=metric,
    )

    if (
        len(matrix) < 2
        or matrix.isna().any().any()
        or set(matrix.columns) != {baseline, challenger}
    ):
        raise ValueError(
            "Paired comparison requires identical nonempty user cohorts"
        )

    delta = (
        matrix[challenger] - matrix[baseline]
    ).to_numpy(float)

    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions)

    for i in range(repetitions):
        draws[i] = delta[
            rng.integers(
                0,
                len(delta),
                len(delta),
            )
        ].mean()

    return {
        "baseline": baseline,
        "challenger": challenger,
        "pool_size": pool_size,
        "metric": metric,
        "mean_difference": float(delta.mean()),
        "ci_low": float(np.quantile(draws, .025)),
        "ci_high": float(np.quantile(draws, .975)),
        "users": len(delta),
        "scope": (
            "descriptive_paired_bootstrap_no_multiplicity_adjustment"
        ),
    }


def summarize_retrieval(
    rows: pd.DataFrame,
) -> pd.DataFrame:
    """They report macro ranking quality, micro recall, and full-depth generation cost."""
    out = []

    for (method, size), group in rows.groupby(
        ["method", "pool_size"],
        sort=True,
    ):
        costs = group.full_depth_generation_ms.dropna()

        out.append({
            "method": method,
            "pool_size": int(size),
            "users": int(len(group)),
            "candidate_recall_micro": float(
                group.candidate_hits.sum()
                / group.positive_targets.sum()
            ),
            "candidate_recall_macro": float(
                group.candidate_recall.mean()
            ),
            "ndcg_at_10": float(
                group.ndcg_at_k.mean()
            ),
            "oracle_ndcg_at_10": float(
                group.oracle_ndcg_at_k.mean()
            ),
            "user_coverage": float(
                (group.candidates > 0).mean()
            ),
            "mean_pool_size": float(
                group.candidates.mean()
            ),
            "full_depth_generation_p95_ms": (
                float(costs.quantile(.95))
                if len(costs)
                else None
            ),
        })

    return pd.DataFrame(out)


