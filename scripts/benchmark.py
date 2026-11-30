"""Audit saved validation rankings and generate paired statistical reports.

They never retrain estimators or evaluate the final test window in this command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tempfile

from pathlib import Path

import duckdb
import pandas as pd

from recsys.evaluation import (
    METHODS,
    evaluate_rankings,
)

from recsys.experiments import (
    annotate_segments,
    load_experiment_config,
    measure_reranking_latency,
    segmented_results,
    statistical_comparison,
)


def _sha256(path: Path) -> str:
    """They fingerprint previously generated artifacts before consuming them."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    """They stop rather than silently continuing when required manifests are absent."""

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def _validation_targets_and_support(
    evaluation_path: Path,
    train_path: Path,
    train_support_path: Path,
    query_users: pd.Series,
) -> tuple[dict[str, set[str]], pd.DataFrame]:
    """They limit target and training-support scans to the saved evaluation cohort."""

    cohort = pd.DataFrame({
        "user_id": (
            query_users.astype(str)
            .to_numpy()
        )
    })

    with duckdb.connect(":memory:") as con:

        con.register(
            "benchmark_users",
            cohort,
        )

        # They read held-out positive targets only for
        # the users included in the saved evaluation cohort.
        observed = con.execute(
            """
            SELECT
                e.user_id,
                e.item_id

            FROM read_parquet(?) AS e

            INNER JOIN benchmark_users AS b
                USING (user_id)

            WHERE e.relevance_label = 1

            GROUP BY
                e.user_id,
                e.item_id
            """,
            [str(evaluation_path)],
        ).fetchall()

        # They derive segmentation attributes exclusively
        # from the retained training history.
        train_support = con.execute(
            """
            WITH positive_history AS (
                SELECT
                    t.user_id,
                    COUNT(*) AS n_positive

                FROM read_parquet(?) AS t

                INNER JOIN benchmark_users AS b
                    USING (user_id)

                WHERE t.relevance_label = 1

                GROUP BY t.user_id
            )

            SELECT
                b.user_id,

                COALESCE(
                    u.train_events, 0
                ) AS train_events,

                COALESCE(
                    p.n_positive, 0
                ) AS train_positive_events

            FROM benchmark_users AS b

            LEFT JOIN read_parquet(?) AS u
                USING (user_id)

            LEFT JOIN positive_history AS p
                USING (user_id)
            """,
            [
                str(train_path),
                str(train_support_path),
            ],
        ).df()

        con.unregister(
            "benchmark_users"
        )

    targets = {
        user: set()
        for user in cohort["user_id"]
    }

    for user, item in observed:
        targets[str(user)].add(
            str(item)
        )

    return (
        targets,
        train_support,
    )


def _validate_provenance(
    root: Path,
    dataset: str,
) -> dict:
    """They verify that ranking outputs, training data and retrieval models belong to one run."""

    base = (
        root / "data" / "processed" / dataset
    )

    ranking = (
        base / "ranking" / "validation"
    )

    stage3_file = (
        base / "modeling" / "manifest.json"
    )

    stage4_dir = (
        root / "artifacts" / "retrieval" / dataset
    )

    stage5_dir = (
        root / "artifacts" / "ranking" / dataset
    )

    stage5_report = _read_json(
        stage5_dir / "fit_summary.json"
    )

    stage5_validation = _read_json(
        ranking / "summary.json"
    )

    stage3 = _read_json(
        stage3_file
    )

    stage4 = _read_json(
        stage4_dir / "fit_manifest.json"
    )

    catalog = _read_json(
        stage4_dir / "catalog.json"
    )

    models = _read_json(
        stage5_dir / "models.json"
    )

    files = (
        base / "events.parquet",
        base / "modeling" / "train.parquet",
        base / "modeling" / "validation.parquet",
        base / "modeling" / "train_user_counts.parquet",
        ranking / "user_metrics.parquet",
        ranking / "candidate_scores.parquet",
        stage4_dir / "neighbors.npz",
    )

    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)

    # They reject outputs generated for another dataset
    # or from the final test rather than external validation.
    if any(
        document.get("dataset") != dataset
        for document in (
            stage3,
            stage4,
            stage5_report,
            stage5_validation,
        )
    ):
        raise ValueError(
            "Stage manifests refer to different datasets"
        )

    if (
        stage5_validation.get("split")
        != "validation"
    ):
        raise ValueError(
            "Only the saved external validation split is supported"
        )

    # They verify the identity of canonical events,
    # training data, chronological policies and retrieval.
    expected_hashes = (
        (
            stage3["source"]["sha256"],
            base / "events.parquet",
        ),
        (
            stage4["source_train_sha256"],
            base / "modeling" / "train.parquet",
        ),
        (
            stage4["source_modeling_manifest_sha256"],
            stage3_file,
        ),
        (
            stage5_report[
                "stage03_manifest_sha256"
            ],
            stage3_file,
        ),
        (
            stage5_report[
                "source_event_sha256"
            ],
            base / "events.parquet",
        ),
        (
            stage5_report[
                "stage04_neighbors_sha256"
            ],
            stage4_dir / "neighbors.npz",
        ),
        (
            stage5_validation[
                "model_provenance"
            ],
            stage4_dir / "neighbors.npz",
        ),
    )

    for expected, path in expected_hashes:
        if expected != _sha256(path):
            raise ValueError(
                "Stale artifact or fingerprint: "
                f"{path}"
            )

    if (
        models["configuration"]["top_k"]
        != stage5_report["configuration"]["top_k"]
    ):
        raise ValueError(
            "Ranking configuration changed between fitting and validation"
        )

    if not catalog.get("items"):
        raise ValueError(
            "The retrieval index has an empty item catalog"
        )

    return {
        "base": base,
        "ranking": ranking,
        "retrieval_dir": stage4_dir,
        "ranking_model_dir": stage5_dir,
        "stage3": stage3,
        "stage4": stage4,
        "stage5": stage5_report,
        "stage5_validation": stage5_validation,
        "catalog_size": len(catalog["items"]),
        "models": models,
    }


def _check_saved_metrics(
    recomputed: pd.DataFrame,
    saved: pd.DataFrame,
) -> None:
    """They detect discrepancies between published Stage 05 results and this independent evaluator."""

    compared = recomputed.merge(
        saved,
        on="user_id",
        suffixes=(
            "_new",
            "_saved",
        ),
        validate="one_to_one",
    )

    if len(compared) != len(recomputed):
        raise ValueError(
            "Saved query cohort differs from independently evaluated cohort"
        )

    # They require agreement on all four metrics,
    # across every model and evaluated user.
    for method in METHODS:
        for metric, original in (
            ("ndcg", "ndcg_at_k"),
            ("recall", "recall_at_k"),
            ("map", "map_at_k"),
            (
                "observed_precision",
                "observed_precision_at_k",
            ),
        ):

            col = f"{method}_{original}"

            if col not in saved:
                raise ValueError(
                    f"Missing saved Stage 05 metric: {col}"
                )

            new_col = (
                f"{method}_{metric}_at_k_new"
            )

            old_col = (
                f"{col}_saved"
            )

            if not pd.api.types.is_numeric_dtype(
                compared[new_col]
            ):
                raise ValueError(
                    f"Invalid metric dtype: {new_col}"
                )

            if not (
                (
                    compared[new_col]
                    - compared[old_col]
                ).abs()
                <= 1e-8
            ).all():
                raise ValueError(
                    "Stage 05 and Stage 06 disagree "
                    f"for {col}"
                )


def _reconstruct_features(
    context: dict,
    dataset: str,
    queries: pd.DataFrame,
    predictions: pd.DataFrame,
    config,
) -> pd.DataFrame:
    """They rebuild pre-window features only for isolated, optional inference timing."""

    from recsys.features import (
        FEATURES,
        build_query_batch,
    )

    from recsys.retrieval import RetrievalIndex

    index = RetrievalIndex.load(
        context["retrieval_dir"]
    )

    base = context["base"]

    with duckdb.connect(":memory:") as con:

        con.execute(
            "SET TimeZone='UTC'"
        )

        # They obtain item recency from positive events
        # in training, not from the validation period.
        last_items = con.execute(
            """
            SELECT
                item_id,
                MAX(timestamp)

            FROM read_parquet(?)

            WHERE relevance_label = 1

            GROUP BY item_id
            """,
            [
                str(
                    base / "modeling" / "train.parquet"
                )
            ],
        ).fetchall()

        batch = build_query_batch(
            con=con,

            source=(
                base / "events.parquet"
            ),

            targets_path=(
                base
                / "modeling"
                / "validation.parquet"
            ),

            cutoff=pd.Timestamp(
                context["stage3"][
                    "temporal_windows"
                ]["train_end_utc"]
            ),

            index=index,
            dataset=dataset,

            modeling_manifest=(
                context["stage3"]
            ),

            item_last_positive={
                str(item): pd.Timestamp(ts)
                for item, ts in last_items
            },

            max_users=len(queries),

            max_candidates=(
                context["stage5"][
                    "configuration"
                ]["max_candidates"]
            ),

            top_k=config.k,

            seed=(
                context["stage5"][
                    "configuration"
                ]["seed"]
            ),
        )

    # They verify that reconstructed features correspond
    # to the exact candidates evaluated in Stage 05.
    cols = [
        "user_id",
        "item_id",
        "retrieval_rank",
    ]

    left = (
        batch.features[cols]
        .sort_values(cols)
        .reset_index(drop=True)
    )

    right = (
        predictions[cols]
        .sort_values(cols)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        left,
        right,
        check_dtype=False,
    )

    if (
        set(batch.query_statistics["user_id"])
        != set(queries["user_id"])
    ):
        raise ValueError(
            "Reconstructed feature cohort differs from the saved evaluation"
        )

    if (
        list(FEATURES)
        != context["models"]["features"]
    ):
        raise ValueError(
            "Feature schema changed after Stage 05 training"
        )

    return batch.features


def _disk_mb(directory: Path) -> float:
    """They report compressed disk footprint rather than mislabeling it as runtime memory."""

    return (
        sum(
            p.stat().st_size
            for p in directory.rglob("*")
            if p.is_file()
        )
        / 1_000_000.0
    )


def _markdown_report(
    summary: dict,
    interval: pd.DataFrame,
    paired: pd.DataFrame,
    segments: pd.DataFrame,
) -> str:
    """They publish aggregate evidence only, never user identifiers or raw outcomes."""

    config = summary["evaluation"]

    by_method = (
        interval.loc[
            interval["metric"] == "ndcg"
        ]
        .set_index("method")
    )

    lines = [
        f"# {summary['dataset']} — Validation Benchmark",
        "",
        "**Status:** Observational offline validation; final test not evaluated.",
        "",
        f"**Primary metric:** NDCG@{config['k']}; "
        f"**users:** {summary['coverage']['evaluated_users']:,}; "
        f"**bootstrap:** {config['bootstrap_replicates']:,} paired user resamples.",
        "",
        "## Ranking quality",
        "",
        (
            f"| Method | Mean NDCG | "
            f"{config['confidence_level']:.0%} CI* | "
            "Catalog coverage@K |"
        ),
        "|:--|--:|--:|--:|",
    ]

    for method in METHODS:

        row = by_method.loc[method]

        coverage = summary["coverage"][
            "catalog_coverage_at_k"
        ][method]

        lines.append(
            f"| {method} | {row['mean']:.4f} | "
            f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}] | "
            f"{coverage:.2%} |"
        )

    lines += [
        "",
        "## Paired differences versus RRF",
        "",
        "| Model | Mean ΔNDCG | Bootstrap CI* | Holm-adjusted p† |",
        "|:--|--:|--:|--:|",
    ]

    for row in paired.itertuples(index=False):

        lines.append(
            f"| {row.method} | "
            f"{row.mean_difference:+.4f} | "
            f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}] | "
            f"{row.p_value_holm:.4f} |"
        )

    lines += [
        "",
        "## Coverage and experimental scope",
        "",
        "- Candidate recall (micro, sampled users): "
        f"{summary['coverage']['candidate_recall_micro']:.2%}.",

        "- Users receiving at least one candidate: "
        f"{summary['coverage']['user_coverage']:.2%}.",

        "- Targets present in the frozen retrieval catalog: "
        f"{summary['coverage']['target_catalog_coverage']:.2%}.",

        "- Targets eligible under the seen-item policy: "
        f"{summary['coverage']['target_eligible_coverage']:.2%}.",
        "",
        "## Segmented diagnostics",
        "",
    ]

    if segments.empty:
        lines.append(
            "No segment reached the predeclared minimum group size."
        )

    else:

        lines += [
            "| Dimension | Segment | Users | RRF NDCG | LambdaMART NDCG |",
            "|:--|:--|--:|--:|--:|",
        ]

        for row in segments.itertuples(index=False):

            lines.append(
                f"| {row.dimension} | "
                f"{row.segment} | "
                f"{row.users} | "
                f"{row.rrf_ndcg_at_k:.4f} | "
                f"{row.lambdamart_ndcg_at_k:.4f} |"
            )

    lines += [
        "",
        "## Computational cost",
        "",
        "- Retrieval fitting elapsed (full pipeline): "
        f"{summary['cost']['retrieval_fit_elapsed_s']:.3f} s.",

        "- Ranker training elapsed (full pipeline): "
        f"{summary['cost']['ranking_fit_elapsed_s']:.3f} s.",

        "- Retrieval artifact footprint: "
        f"{summary['cost']['retrieval_disk_mb']:.2f} MB.",

        "- Ranking artifact footprint: "
        f"{summary['cost']['ranking_disk_mb']:.2f} MB.",
    ]

    if summary["latency"]:

        lines += [
            "",
            "Warm per-query **reranking** latency "
            "(scoring plus ordering; excludes retrieval, "
            "feature construction, I/O and HTTP):",
            "",
            "| Model | P50 (ms) | P95 (ms) | Calls |",
            "|:--|--:|--:|--:|",
        ]

        for entry in summary["latency"]:

            lines.append(
                f"| {entry['method']} | "
                f"{entry['p50_ms']:.3f} | "
                f"{entry['p95_ms']:.3f} | "
                f"{entry['calls']} |"
            )

    lines += [
        "",
        "## Statistical interpretation and limitations",
        "",
        "* CIs are percentile bootstrap intervals; they condition "
        "on the sampled users and fitted models, and do not "
        "measure retraining uncertainty.",

        "* † Paired sign-flip tests assume exchangeable signs "
        "under the null; Holm correction applies to the three "
        "predeclared NDCG comparisons **within this dataset**.",

        "* Only users with at least one observed-positive "
        "future target entered the sampling frame. Missing "
        "interactions are not known negatives.",

        "* Popularity and kNN stand-alone results from Stage 04 "
        "are **not** pooled into this ranking comparison because "
        "their samples may differ.",

        "* Segments based on target eligibility are post-outcome "
        "diagnostic slices; they must not be turned into "
        "predictive features.",

        "* Offline metrics cannot establish causal changes to "
        "clicks, revenue or transactions. No final-test "
        "metrics are reported here.",
        "",
        "*Intervals use paired user-bootstrap percentile resampling.*",
        "",
        "[Back to project](../../README.md)",
        "",
    ]

    return "\n".join(lines)


def run_benchmark(
    *,
    root: Path,
    dataset: str,
    config_path: Path,
    overwrite: bool = False,
    measure_latency: bool = True,
    publish_report: bool = True,
) -> dict:
    """They reproduce statistical comparisons from frozen Stage 05 outputs."""

    root = root.resolve()

    if dataset not in {
        "movielens-1m",
        "retailrocket",
        "amazon-video-games",
    }:
        raise ValueError(
            "Unsupported benchmark dataset"
        )

    config = load_experiment_config(
        (
            config_path
            if config_path.is_absolute()
            else root / config_path
        )
    )

    context = _validate_provenance(
        root,
        dataset,
    )

    rank_cfg = context["stage5"][
        "configuration"
    ]

    if config.k != rank_cfg["top_k"]:
        raise ValueError(
            "Evaluation K must match the Stage 05 ranking K"
        )

    base = context["base"]
    rank_dir = context["ranking"]

    out = (
        base / "benchmark" / "validation"
    )

    public = (
        root
        / "reports"
        / "benchmark"
        / f"{dataset}_validation.md"
    )

    if out.exists() and not overwrite:
        raise FileExistsError(
            f"Benchmark artifacts already exist: {out}"
        )

    if (
        publish_report
        and public.exists()
        and not overwrite
    ):
        raise FileExistsError(
            f"Curated report already exists: {public}"
        )

    # They use saved Stage 05 queries and scores instead
    # of regenerating predictions or changing the cohort.
    query_stats = pd.read_parquet(
        rank_dir / "user_metrics.parquet"
    )

    predictions = pd.read_parquet(
        rank_dir / "candidate_scores.parquet"
    )

    targets, train_support = (
        _validation_targets_and_support(
            base / "modeling" / "validation.parquet",
            base / "modeling" / "train.parquet",
            base / "modeling" / "train_user_counts.parquet",
            query_stats["user_id"],
        )
    )

    per_user, topk, coverage = evaluate_rankings(
        predictions,
        query_stats,
        targets,
        k=config.k,
        catalog_size=context["catalog_size"],
    )

    # They require exact evaluation-method agreement
    # before performing statistical analysis.
    _check_saved_metrics(
        per_user,
        query_stats,
    )

    estimates, paired = statistical_comparison(
        per_user,
        config,
    )

    per_user = annotate_segments(
        per_user,
        train_support,
    )

    segments = segmented_results(
        per_user,
        config.min_segment_users,
    )

    # They optionally reconstruct the historical features
    # to measure warm ranking latency without using labels.
    latency = pd.DataFrame()

    if measure_latency:

        from recsys.features import FEATURES
        from recsys.ranking import RankingModels

        features = _reconstruct_features(
            context,
            dataset,
            query_stats,
            predictions,
            config,
        )

        models = RankingModels.load(
            context["ranking_model_dir"]
        )

        latency = measure_reranking_latency(
            models,
            features,
            config,
            FEATURES,
        )

    summary = {
        "dataset": dataset,
        "split": "validation",

        "evaluation": {
            name: getattr(config, name)
            for name in config.__dataclass_fields__
        },

        "analysis_population": {
            "selection": (
                "Stage 05 deterministic positive-target-user sample"
            ),

            "selected_users": len(per_user),

            "positive_target_users_full_window": (
                context["stage5_validation"][
                    "positive_target_user_population"
                ]
            ),

            "no_final_test_access": True,
        },

        "coverage": coverage,

        "model_metric_intervals": (
            estimates.to_dict(
                orient="records"
            )
        ),

        "paired_comparisons_vs_rrf": (
            paired.to_dict(
                orient="records"
            )
        ),

        "segments": (
            segments.to_dict(
                orient="records"
            )
        ),

        "latency": (
            latency.to_dict(
                orient="records"
            )
        ),

        "cost": {
            "retrieval_fit_elapsed_s": float(
                context["stage4"][
                    "fit_elapsed_seconds"
                ]
            ),

            "ranking_fit_elapsed_s": float(
                context["stage5"][
                    "elapsed_seconds"
                ]
            ),

            "retrieval_disk_mb": _disk_mb(
                context["retrieval_dir"]
            ),

            "ranking_disk_mb": _disk_mb(
                context["ranking_model_dir"]
            ),

            "cost_scope": (
                "full-pipeline training elapsed and compressed "
                "artifact footprint; not per-estimator fit time or RAM"
            ),

            "latency_scope": (
                "warm in-process reranking (model scoring plus ordering); "
                "excludes retrieval, feature generation, and I/O"
            ),
        },

        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },

        # They record the exact source artifacts used for
        # this statistical evaluation.
        "provenance": {
            "candidate_scores_sha256": _sha256(
                rank_dir / "candidate_scores.parquet"
            ),

            "user_metrics_sha256": _sha256(
                rank_dir / "user_metrics.parquet"
            ),

            "model_fit_summary_sha256": _sha256(
                context["ranking_model_dir"]
                / "fit_summary.json"
            ),

            "retrieval_neighbors_sha256": _sha256(
                context["retrieval_dir"]
                / "neighbors.npz"
            ),
        },

        "limitations": [
            "User-bootstrap uncertainty conditions on one fitted model and a sampled positive-target cohort.",

            "Observed-hit Precision@K is not unbiased relevance or CTR.",

            "Only paired RRF comparisons on primary NDCG@K receive exploratory Holm-adjusted p-values.",

            "No final test split was loaded or evaluated.",
        ],
    }

    # They write results into a temporary directory
    # and publish only completed statistical artifacts.
    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".benchmark-",
        dir=out.parent,
    ) as tmp:

        staging = (
            Path(tmp) / "validation"
        )

        staging.mkdir()

        per_user.to_parquet(
            staging / "per_user_metrics.parquet",
            index=False,
        )

        topk.to_parquet(
            staging / "topk_predictions.parquet",
            index=False,
        )

        estimates.to_csv(
            staging / "confidence_intervals.csv",
            index=False,
        )

        paired.to_csv(
            staging / "paired_comparisons.csv",
            index=False,
        )

        segments.to_csv(
            staging / "segment_metrics.csv",
            index=False,
        )

        if not latency.empty:
            latency.to_csv(
                staging / "scoring_latency.csv",
                index=False,
            )

        (
            staging / "summary.json"
        ).write_text(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        if out.exists():
            shutil.rmtree(out)

        shutil.move(
            str(staging),
            str(out),
        )

    # They publish an aggregate Markdown report without
    # exposing individual user IDs or outcome records.
    if publish_report:

        public.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        public.write_text(
            _markdown_report(
                summary,
                estimates,
                paired,
                segments,
            ),
            encoding="utf-8",
        )

    return summary


def main() -> None:
    """They provide a validation-only CLI with optional measurement and publication."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=(
            "movielens-1m",
            "retailrocket",
            "amazon-video-games",
        ),
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/evaluation.toml"
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--skip-latency",
        action="store_true",
    )

    parser.add_argument(
        "--no-publish-report",
        action="store_true",
    )

    args = parser.parse_args()

    report = run_benchmark(
        root=args.project_root,
        dataset=args.dataset,
        config_path=args.config,
        overwrite=args.overwrite,
        measure_latency=not args.skip_latency,
        publish_report=not args.no_publish_report,
    )

    print(
        json.dumps(
            {
                "dataset": report["dataset"],

                "evaluated_users": report[
                    "coverage"
                ]["evaluated_users"],

                "candidate_recall_micro": report[
                    "coverage"
                ]["candidate_recall_micro"],

                "paired_comparisons": report[
                    "paired_comparisons_vs_rrf"
                ],

                "status": (
                    "validation_benchmark_completed"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
