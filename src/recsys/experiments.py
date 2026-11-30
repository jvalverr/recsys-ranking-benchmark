"""Run paired uncertainty estimates and segment diagnostics on saved ranking outputs.

They treat users as the unit of resampling, retain identical cohorts across
models, and separate exploratory inference from confirmed product impact.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from time import perf_counter_ns
import tomllib

import numpy as np
import pandas as pd

from recsys.evaluation import (
    METHODS,
    METRICS,
)


@dataclass(frozen=True)
class ExperimentConfig:
    """They make inferential choices explicit and reproducible."""

    k: int = 10
    confidence_level: float = 0.95

    bootstrap_replicates: int = 2000
    permutation_replicates: int = 5000

    min_segment_users: int = 30
    seed: int = 42

    latency_queries: int = 100
    latency_repeats: int = 3
    latency_warmups: int = 1

    def __post_init__(self) -> None:
        for name in (
            "k",
            "bootstrap_replicates",
            "permutation_replicates",
            "min_segment_users",
            "latency_queries",
            "latency_repeats",
            "latency_warmups",
        ):

            value = getattr(self, name)

            minimum = (
                0
                if name == "latency_warmups"
                else 1
            )

            if (
                not isinstance(value, int)
                or value < minimum
            ):
                raise ValueError(
                    f"{name} must be an integer >= {minimum}"
                )

        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                "confidence_level must be strictly between 0 and 1"
            )

        if not isinstance(self.seed, int):
            raise ValueError(
                "seed must be an integer"
            )


def load_experiment_config(
    path: Path,
) -> ExperimentConfig:
    """They reject unknown configuration keys rather than silently ignoring them."""

    with Path(path).open("rb") as handle:
        settings = tomllib.load(
            handle
        ).get("evaluation", {})

    unsupported = set(settings) - {
        entry.name
        for entry in fields(ExperimentConfig)
    }

    if unsupported:
        raise ValueError(
            "Unsupported evaluation settings: "
            f"{sorted(unsupported)}"
        )

    return ExperimentConfig(**settings)


def _paired_bootstrap_means(
    values: np.ndarray,
    config: ExperimentConfig,
) -> np.ndarray:
    """They resample complete user rows to preserve correlations among models."""

    n_users, n_metrics = values.shape

    if (
        n_users < 2
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "At least two complete user observations are required"
        )

    rng = np.random.default_rng(
        config.seed
    )

    out = np.empty(
        (
            config.bootstrap_replicates,
            n_metrics,
        ),
        dtype=float,
    )

    # They use bounded batches rather than allocating
    # the complete bootstrap x users x metrics tensor.
    for start in range(
        0,
        config.bootstrap_replicates,
        64,
    ):

        end = min(
            start + 64,
            config.bootstrap_replicates,
        )

        indices = rng.integers(
            0,
            n_users,
            size=(
                end - start,
                n_users,
            ),
        )

        out[start:end] = (
            values[indices]
            .mean(axis=1)
        )

    return out


def _paired_signflip_p(
    differences: np.ndarray,
    repeats: int,
    rng,
) -> float:
    """They use an exploratory paired sign-flip randomization test for mean differences."""

    if np.allclose(differences, 0.0):
        return 1.0

    observed = abs(
        float(differences.mean())
    )

    extreme = 0

    for start in range(0, repeats, 128):

        count = min(
            128,
            repeats - start,
        )

        signs = rng.choice(
            (-1.0, 1.0),
            size=(
                count,
                len(differences),
            ),
        )

        simulated = np.abs(
            (
                signs * differences
            ).mean(axis=1)
        )

        extreme += int(
            np.count_nonzero(
                simulated >= observed - 1e-15
            )
        )

    return (
        (extreme + 1)
        / (repeats + 1)
    )


def _holm_adjust(
    pvalues: list[float],
) -> list[float]:
    """They control family-wise error across the predeclared primary comparisons."""

    ordered = sorted(
        range(len(pvalues)),
        key=lambda index: pvalues[index],
    )

    adjusted = [
        1.0
    ] * len(pvalues)

    running = 0.0

    for rank, index in enumerate(ordered):
        running = max(
            running,
            (
                len(pvalues) - rank
            ) * pvalues[index],
        )

        adjusted[index] = min(
            1.0,
            running,
        )

    return adjusted


def statistical_comparison(
    per_user: pd.DataFrame,
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """They estimate method CIs and paired gains relative to frozen RRF ordering."""

    if per_user[
        "user_id"
    ].duplicated().any():
        raise ValueError(
            "Statistical units must contain one row per user"
        )

    metric_columns = [
        f"{method}_{metric}_at_k"
        for method in METHODS
        for metric in METRICS
    ]

    missing = (
        set(metric_columns)
        - set(per_user)
    )

    if missing:
        raise ValueError(
            "Missing per-user statistics: "
            f"{sorted(missing)}"
        )

    data = per_user[
        metric_columns
    ].to_numpy(dtype=float)

    # They use identical bootstrap indices for every model,
    # preserving the paired design of the experiment.
    replicates = _paired_bootstrap_means(
        data,
        config,
    )

    lower_q = (
        (1.0 - config.confidence_level)
        / 2.0
    )

    upper_q = 1.0 - lower_q

    lower = np.quantile(
        replicates,
        lower_q,
        axis=0,
    )

    upper = np.quantile(
        replicates,
        upper_q,
        axis=0,
    )

    averages = data.mean(axis=0)

    estimates = pd.DataFrame([
        {
            "method": method,
            "metric": metric,
            "mean": float(averages[i]),
            "ci_low": float(lower[i]),
            "ci_high": float(upper[i]),
            "users": int(len(per_user)),
        }
        for i, (method, metric) in enumerate(
            (
                (method, metric)
                for method in METHODS
                for metric in METRICS
            )
        )
    ])

    # They predeclare three tests on NDCG@K only.
    # The remaining metric intervals are descriptive.
    baseline = "rrf_ndcg_at_k"

    rng = np.random.default_rng(
        config.seed + 1
    )

    differences = []

    for method in METHODS[1:]:

        key = f"{method}_ndcg_at_k"

        delta_users = (
            per_user[key]
            - per_user[baseline]
        ).to_numpy(dtype=float)

        i = metric_columns.index(key)
        j = metric_columns.index(baseline)

        boot_delta = (
            replicates[:, i]
            - replicates[:, j]
        )

        differences.append({
            "method": method,
            "baseline": "rrf",
            "metric": "ndcg",

            "mean_difference": float(
                delta_users.mean()
            ),

            "ci_low": float(
                np.quantile(
                    boot_delta,
                    lower_q,
                )
            ),

            "ci_high": float(
                np.quantile(
                    boot_delta,
                    upper_q,
                )
            ),

            "p_value_signflip": float(
                _paired_signflip_p(
                    delta_users,
                    config.permutation_replicates,
                    rng,
                )
            ),

            "users": int(
                len(per_user)
            ),
        })

    adjusted = _holm_adjust([
        entry["p_value_signflip"]
        for entry in differences
    ])

    for entry, p in zip(
        differences,
        adjusted,
    ):
        entry["p_value_holm"] = float(p)

    return (
        estimates,
        pd.DataFrame(differences),
    )


def annotate_segments(
    per_user: pd.DataFrame,
    train_support: pd.DataFrame,
) -> pd.DataFrame:
    """They segment evaluation queries using training history and target availability."""

    if train_support[
        "user_id"
    ].duplicated().any():
        raise ValueError(
            "Training support table must contain distinct users"
        )

    required = {
        "user_id",
        "train_events",
        "train_positive_events",
    }

    if not required.issubset(
        train_support
    ):
        raise ValueError(
            "Training support table needs "
            f"{sorted(required)}"
        )

    merged = per_user.merge(
        train_support[
            list(required)
        ],
        on="user_id",
        how="left",
        validate="one_to_one",
    )

    # They assign missing training histories to zero rather
    # than excluding previously unseen evaluation users.
    for name in (
        "train_events",
        "train_positive_events",
    ):
        merged[name] = (
            merged[name]
            .fillna(0)
            .astype(int)
        )

    counts = merged["train_events"]

    merged["activity_segment"] = np.select(
        [
            counts.eq(0),
            counts.le(2),
            counts.le(9),
        ],
        [
            "new_user",
            "1-2_events",
            "3-9_events",
        ],
        default="10+_events",
    )

    merged["personalization_segment"] = np.where(
        merged["train_positive_events"] > 0,
        "has_positive_train_history",
        "no_positive_train_history",
    )

    # They use target availability only for retrospective
    # evaluation, never as a predictive model feature.
    merged["target_availability_segment"] = np.where(
        (
            merged["target_eligible_count"]
            == merged["targets"]
        ),
        "all_targets_eligible",
        "some_targets_not_eligible",
    )

    return merged


def segmented_results(
    per_user: pd.DataFrame,
    min_users: int,
) -> pd.DataFrame:
    """They publish descriptive slices only when the sample size is sufficient."""

    rows = []

    for dimension in (
        "activity_segment",
        "personalization_segment",
        "target_availability_segment",
    ):

        for label, frame in per_user.groupby(
            dimension,
            sort=True,
        ):

            if len(frame) < min_users:
                continue

            row = {
                "dimension": dimension,
                "segment": label,
                "users": len(frame),

                "candidate_recall_macro": float(
                    frame["candidate_recall"].mean()
                ),
            }

            for method in METHODS:
                row[
                    f"{method}_ndcg_at_k"
                ] = float(
                    frame[
                        f"{method}_ndcg_at_k"
                    ].mean()
                )

            rows.append(row)

    return pd.DataFrame(
        rows,
        columns=[
            "dimension",
            "segment",
            "users",
            "candidate_recall_macro",
            *(
                f"{method}_ndcg_at_k"
                for method in METHODS
            ),
        ],
    )


def measure_reranking_latency(
    models,
    features: pd.DataFrame,
    config: ExperimentConfig,
    feature_names: tuple[str, ...],
) -> pd.DataFrame:
    """They measure warm per-query model scoring plus ordering, excluding retrieval and I/O."""

    columns = [
        "method",
        "queries",
        "calls",
        "p50_ms",
        "p95_ms",
        "mean_ms",
    ]

    if features.empty:
        return pd.DataFrame(columns=columns)

    rng = np.random.default_rng(
        config.seed
    )

    groups = {
        str(user): part
        for user, part in features.groupby(
            "user_id",
            sort=False,
        )
    }

    ids = sorted(groups)

    chosen = rng.choice(
        ids,
        size=min(
            len(ids),
            config.latency_queries,
        ),
        replace=False,
    )

    measures = []

    # They prepare identical feature matrices outside the
    # timed section, isolating reranking from feature generation.
    requests = []

    for user in chosen:

        part = groups[str(user)]

        requests.append((
            part[
                list(feature_names)
            ].astype("float64"),

            part["item_id"]
            .astype(str)
            .to_numpy(),

            part["retrieval_rank"]
            .to_numpy(dtype=int),
        ))

    for method in (
        "rrf",
        *models.estimators,
    ):

        times = []

        estimator = models.estimators.get(
            method
        )

        for X, item_ids, initial_ranks in requests:

            def order_items() -> None:

                if method == "rrf":
                    np.lexsort((
                        item_ids,
                        initial_ranks,
                    ))
                    return

                if method == "lambdamart":
                    scores = np.asarray(
                        estimator.predict(X),
                        dtype=float,
                    )

                else:
                    scores = np.asarray(
                        estimator.predict_proba(X)[:, 1],
                        dtype=float,
                    )

                np.lexsort((
                    item_ids,
                    -scores,
                ))

            # They warm up the estimator before measuring
            # repeated per-query inference operations.
            for _ in range(
                config.latency_warmups
            ):
                order_items()

            for _ in range(
                config.latency_repeats
            ):

                start = perf_counter_ns()
                order_items()

                times.append(
                    (
                        perf_counter_ns() - start
                    ) / 1_000_000.0
                )

        measures.append({
            "method": method,
            "queries": len(chosen),
            "calls": len(times),

            "p50_ms": float(
                np.percentile(times, 50)
            ),

            "p95_ms": float(
                np.percentile(times, 95)
            ),

            "mean_ms": float(
                np.mean(times)
            ),
        })

    return pd.DataFrame(
        measures,
        columns=columns,
    )
