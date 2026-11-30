"""Train ranking models on an inner chronological window and evaluate on external validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import duckdb
import pandas as pd

from recsys.features import (
    build_query_batch,
    FEATURES,
)

from recsys.preprocessing import (
    ModelingConfig,
    feedback_projection,
    filter_train_by_support,
)

from recsys.ranking import (
    RankingModels,
    evaluate_models,
    load_ranking_config,
)

from recsys.retrieval import RetrievalIndex

from recsys.utils import (
    sql_literal,
    write_json,
)


def _sha256(path: Path) -> str:
    """They fingerprint source artifacts to prevent evaluation with stale fitted models."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _sources(
    root: Path,
    dataset: str,
) -> tuple[Path, Path, Path, Path]:
    """They reuse the canonical Stage 03 and Stage 04 artifact locations."""

    data = (
        root
        / "data"
        / "processed"
        / dataset
    )

    manifest = (
        data
        / "modeling"
        / "manifest.json"
    )

    fit = (
        root
        / "artifacts"
        / "retrieval"
        / dataset
        / "fit_manifest.json"
    )

    neighbors = (
        fit.parent / "neighbors.npz"
    )

    for path in (
        data / "events.parquet",
        data / "modeling" / "train.parquet",
        manifest,
        fit,
        neighbors,
    ):

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing prerequisite: {path}"
            )

    return (
        data,
        manifest,
        fit,
        neighbors,
    )


def _validated_context(
    root: Path,
    dataset: str,
):
    """They ensure that the frozen retrieval index matches the current training artifacts."""

    data, manifest_file, fit_file, neighbors = (
        _sources(root, dataset)
    )

    stage3 = json.loads(
        manifest_file.read_text(
            encoding="utf-8"
        )
    )

    stage4 = json.loads(
        fit_file.read_text(
            encoding="utf-8"
        )
    )

    if (
        stage3.get("dataset") != dataset
        or stage4.get("dataset") != dataset
    ):
        raise ValueError(
            "Stage manifests refer to a different dataset"
        )

    # They reject an event file modified after
    # the Stage 03 preparation.
    expected = (
        stage3.get("source", {})
        .get("sha256")
    )

    if (
        expected
        and expected != _sha256(
            data / "events.parquet"
        )
    ):
        raise ValueError(
            "Canonical events changed after Stage 03; "
            "rebuild modeling artifacts"
        )

    if (
        stage4["source_train_sha256"]
        != _sha256(
            data / "modeling" / "train.parquet"
        )
    ):
        raise ValueError(
            "The Stage 04 index was fitted "
            "on a different training dataset"
        )

    if (
        stage4[
            "source_modeling_manifest_sha256"
        ]
        != _sha256(manifest_file)
    ):
        raise ValueError(
            "Stage 03 modeling manifest changed; "
            "refit Stage 04 retrieval"
        )

    return (
        data,
        stage3,
        stage4,
        neighbors,
    )


def _item_last_positive(
    con: duckdb.DuckDBPyConnection,
    labeled_training: Path,
) -> dict:
    """They derive item recency exclusively from positive events available at index fitting."""

    rows = con.execute(
        """
        SELECT
            item_id,
            MAX(timestamp) AS last_positive
        FROM read_parquet(?)
        WHERE relevance_label = 1
        GROUP BY item_id
        """,
        [str(labeled_training)],
    ).fetchall()

    return {
        str(item): pd.Timestamp(when)
        for item, when in rows
    }


def _fit_index(
    con: duckdb.DuckDBPyConnection,
    history: Path,
    config,
):
    """They refit retrieval on the inner history rather than using the outer index."""

    pairs = con.execute(
        """
        SELECT
            user_id,
            item_id,
            MAX(timestamp) AS last_event
        FROM read_parquet(?)
        WHERE relevance_label = 1
        GROUP BY user_id, item_id
        """,
        [str(history)],
    ).df()

    return RetrievalIndex.fit(
        pairs,
        config,
    )


def _copy_labeled_window(
    con: duckdb.DuckDBPyConnection,
    source: Path,
    output: Path,
    projection: str,
    lower: pd.Timestamp | None,
    upper: pd.Timestamp,
) -> None:
    """They materialize chronological windows with the original dataset-specific feedback policy."""

    bounds = [
        (
            f"e.timestamp < "
            f"{sql_literal(upper.isoformat())}"
            "::TIMESTAMPTZ"
        )
    ]

    if lower is not None:

        bounds.append(
            (
                "e.timestamp >= "
                f"{sql_literal(lower.isoformat())}"
                "::TIMESTAMPTZ"
            )
        )

    sql = (
        f"SELECT e.*, {projection} "
        f"FROM read_parquet({sql_literal(source)}) e "
        f"WHERE {' AND '.join(bounds)}"
    )

    con.execute(
        f"COPY ({sql}) "
        f"TO {sql_literal(output)} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def fit_ranking(
    root: Path,
    dataset: str,
    config_file: Path,
    *,
    overwrite: bool = False,
) -> dict:
    """They fit pointwise and listwise models without accessing external validation targets."""

    root = root.resolve()

    data, stage3, _, neighbors = (
        _validated_context(
            root,
            dataset,
        )
    )

    config_file = (
        config_file
        if config_file.is_absolute()
        else root / config_file
    )

    config = load_ranking_config(
        config_file
    )

    outer_index = RetrievalIndex.load(
        neighbors.parent
    )

    if (
        config.top_k
        != outer_index.config.final_k
    ):
        raise ValueError(
            "ranking.top_k must match "
            "the Stage 04 retrieval final_k"
        )

    model_dir = (
        root
        / "artifacts"
        / "ranking"
        / dataset
    )

    if model_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Ranking models exist: {model_dir}; "
            "use --overwrite"
        )

    started = perf_counter()

    train_end = pd.Timestamp(
        stage3["temporal_windows"][
            "train_end_utc"
        ]
    )

    modeling_cfg = ModelingConfig(
        **stage3["configuration"]
    )

    projection = feedback_projection(
        dataset,
        modeling_cfg,
    )

    source = data / "events.parquet"

    model_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # They isolate all intermediate training artifacts
    # from published models and external validation data.
    with tempfile.TemporaryDirectory(
        prefix=".ranking-train-",
        dir=model_dir.parent,
    ) as tmp:

        temporary = Path(tmp)
        output = temporary / "models"

        output.mkdir()

        with duckdb.connect(":memory:") as con:

            con.execute(
                "SET TimeZone='UTC'"
            )

            # They derive the internal split exclusively
            # from timestamps inside the outer training period.
            inner = con.execute(
                """
                SELECT
                    QUANTILE_DISC(timestamp, ?)
                FROM read_parquet(?)
                WHERE timestamp < ?
                """,
                [
                    config.inner_history_fraction,
                    str(source),
                    train_end.to_pydatetime(),
                ],
            ).fetchone()[0]

            if inner is None:
                raise ValueError(
                    "The outer training period is empty"
                )

            inner_cutoff = pd.Timestamp(
                inner
            )

            if inner_cutoff >= train_end:
                raise ValueError(
                    "The inner holdout period is empty"
                )

            early = (
                temporary
                / "inner_history.parquet"
            )

            future = (
                temporary
                / "inner_targets.parquet"
            )

            _copy_labeled_window(
                con,
                source,
                early,
                projection,
                None,
                inner_cutoff,
            )

            _copy_labeled_window(
                con,
                source,
                future,
                projection,
                inner_cutoff,
                train_end,
            )

            # They recompute support filtering using only
            # inner-history events, avoiding future-driven
            # eligibility decisions.
            filtered, support_stats = (
                filter_train_by_support(
                    con,
                    early,
                    temporary,
                    modeling_cfg,
                )
            )

            inner_index = _fit_index(
                con,
                filtered,
                outer_index.config,
            )

            item_last = _item_last_positive(
                con,
                filtered,
            )

            batch = build_query_batch(
                con=con,
                source=source,
                targets_path=future,
                cutoff=inner_cutoff,
                index=inner_index,
                dataset=dataset,
                modeling_manifest=stage3,
                item_last_positive=item_last,
                max_users=config.max_train_users,
                max_candidates=config.max_candidates,
                top_k=config.top_k,
                seed=config.seed,
            )

        trained, training_stats = (
            RankingModels.fit(
                batch.features,
                config,
            )
        )

        trained.save(
            output,
            training_stats,
        )

        report = {
            "dataset": dataset,
            "stage": "05_ranking_models",
            "status": "fitted",

            "inner_history_end_utc": (
                inner_cutoff.isoformat()
            ),

            "outer_training_end_utc": (
                train_end.isoformat()
            ),

            "inner_history_support_filter": (
                support_stats
            ),

            "inner_retrieval_fit_statistics": (
                inner_index.fit_stats
            ),

            "training_queries_sampled": (
                batch.selected_users
            ),

            "training_query_population": (
                batch.population_positive_users
            ),

            "training_query_retrieval_hits": int(
                batch.query_statistics[
                    "candidate_hits"
                ].sum()
            ),

            "training_queries_with_positive_candidates": int(
                (
                    batch.query_statistics[
                        "candidate_hits"
                    ] > 0
                ).sum()
            ),

            "ranking_training": (
                training_stats
            ),

            "configuration": asdict(
                config
            ),

            "features": list(
                FEATURES
            ),

            "source_event_sha256": (
                _sha256(source)
            ),

            "stage03_manifest_sha256": (
                _sha256(
                    data
                    / "modeling"
                    / "manifest.json"
                )
            ),

            "stage04_neighbors_sha256": (
                _sha256(neighbors)
            ),

            "elapsed_seconds": round(
                perf_counter() - started,
                3,
            ),

            "interpretation": (
                "Only candidates recovered using inner "
                "historical interactions are labeled; "
                "missing future interactions are weak "
                "proxy negatives."
            ),
        }

        write_json(
            report,
            output / "fit_summary.json",
        )

        if model_dir.exists():
            shutil.rmtree(
                model_dir
            )

        shutil.move(
            str(output),
            str(model_dir),
        )

    return report


def evaluate_ranking(
    root: Path,
    dataset: str,
    *,
    max_users: int | None = None,
    overwrite: bool = False,
) -> dict:
    """They score external validation candidates using frozen full-train retrieval and rankers."""

    root = root.resolve()

    data, stage3, _, neighbors = (
        _validated_context(
            root,
            dataset,
        )
    )

    model_dir = (
        root
        / "artifacts"
        / "ranking"
        / dataset
    )

    report_file = (
        model_dir
        / "fit_summary.json"
    )

    if not report_file.is_file():
        raise FileNotFoundError(
            f"Fit ranking models first: {report_file}"
        )

    fitted = json.loads(
        report_file.read_text(
            encoding="utf-8"
        )
    )

    # They reject stale rankers whenever canonical data,
    # chronological policies, or retrieval indexes change.
    for key, path in (
        (
            "source_event_sha256",
            data / "events.parquet",
        ),
        (
            "stage03_manifest_sha256",
            data / "modeling" / "manifest.json",
        ),
        (
            "stage04_neighbors_sha256",
            neighbors,
        ),
    ):

        if fitted[key] != _sha256(path):
            raise ValueError(
                "Fitted ranker provenance is stale: "
                f"{key}"
            )

    if fitted.get("dataset") != dataset:
        raise ValueError(
            "Fitted ranking model belongs to another dataset"
        )

    models = RankingModels.load(
        model_dir
    )

    index = RetrievalIndex.load(
        neighbors.parent
    )

    config = models.config

    if (
        config.top_k
        != index.config.final_k
    ):
        raise ValueError(
            "Ranking and retrieval metric cutoffs "
            "no longer agree"
        )

    sample_size = (
        config.max_eval_users
        if max_users is None
        else max_users
    )

    output_dir = (
        data
        / "ranking"
        / "validation"
    )

    if (
        output_dir.exists()
        and not overwrite
    ):
        raise FileExistsError(
            f"Validation results exist: {output_dir}; "
            "use --overwrite"
        )

    started = perf_counter()

    with duckdb.connect(":memory:") as con:

        con.execute(
            "SET TimeZone='UTC'"
        )

        batch = build_query_batch(
            con=con,
            source=data / "events.parquet",
            targets_path=(
                data
                / "modeling"
                / "validation.parquet"
            ),
            cutoff=pd.Timestamp(
                stage3["temporal_windows"][
                    "train_end_utc"
                ]
            ),
            index=index,
            dataset=dataset,
            modeling_manifest=stage3,
            item_last_positive=(
                _item_last_positive(
                    con,
                    data
                    / "modeling"
                    / "train.parquet",
                )
            ),
            max_users=sample_size,
            max_candidates=config.max_candidates,
            top_k=config.top_k,
            seed=config.seed,
        )

    summary, per_user, scored = (
        evaluate_models(
            batch,
            models,
        )
    )

    summary.update({
        "dataset": dataset,
        "split": "validation",
        "status": "evaluated",
        "retrieval_index": (
            "frozen_full_training_index"
        ),
        "feature_history": (
            "strictly_before_validation_window"
        ),
        "model_provenance": fitted[
            "stage04_neighbors_sha256"
        ],
        "elapsed_seconds": round(
            perf_counter() - started,
            3,
        ),
    })

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # They publish results only after completing evaluation.
    # Candidate scores are stored without future relevance labels.
    with tempfile.TemporaryDirectory(
        prefix=".ranking-validation-",
        dir=output_dir.parent,
    ) as tmp:

        staged = (
            Path(tmp) / "validation"
        )

        staged.mkdir()

        per_user.to_parquet(
            staged / "user_metrics.parquet",
            index=False,
        )

        scored.to_parquet(
            staged / "candidate_scores.parquet",
            index=False,
        )

        write_json(
            summary,
            staged / "summary.json",
        )

        if output_dir.exists():
            shutil.rmtree(
                output_dir
            )

        shutil.move(
            str(staged),
            str(output_dir),
        )

    return summary


def main() -> None:
    """They provide distinct fitting and validation commands with explicit overwrite control."""

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    subparsers = parser.add_subparsers(
        dest="action",
        required=True,
    )

    for action in (
        "fit",
        "evaluate",
    ):

        sub = subparsers.add_parser(
            action
        )

        sub.add_argument(
            "--dataset",
            required=True,
            choices=[
                "movielens-1m",
                "retailrocket",
                "amazon-video-games",
            ],
        )

        sub.add_argument(
            "--project-root",
            type=Path,
            default=Path("."),
        )

        sub.add_argument(
            "--overwrite",
            action="store_true",
        )

        if action == "fit":

            sub.add_argument(
                "--config",
                type=Path,
                default=Path(
                    "configs/ranking.toml"
                ),
            )

        else:

            sub.add_argument(
                "--max-users",
                type=int,
            )

    args = parser.parse_args()

    if args.action == "fit":

        report = fit_ranking(
            args.project_root,
            args.dataset,
            args.config,
            overwrite=args.overwrite,
        )

    else:

        report = evaluate_ranking(
            args.project_root,
            args.dataset,
            max_users=args.max_users,
            overwrite=args.overwrite,
        )

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
