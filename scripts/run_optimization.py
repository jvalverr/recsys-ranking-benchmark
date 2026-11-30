"""Run exploratory Stage 07 retrieval sensitivity and retrained feature ablations."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from time import perf_counter_ns

import duckdb
import numpy as np
import pandas as pd

from recsys.ablations import FEATURE_GROUPS, group_diagnostics, mask_features
from recsys.als_baseline import ALSConfig, ALSRetriever, load_als_pairs
from recsys.features import FEATURES, build_query_batch
from recsys.optimization import (
    candidate_variants, evaluate_prefixes, fuse_rankings, load_optimization_config,
    paired_delta_ci, recent_popularity, summarize_retrieval, observed_metrics,
)
from recsys.preprocessing import ModelingConfig, feedback_projection, filter_train_by_support
from recsys.ranking import RankingModels, evaluate_models, informative_training_groups
from recsys.retrieval import RetrievalIndex
from scripts.benchmark import _validate_provenance
from scripts.run_ranking import _copy_labeled_window, _fit_index, _item_last_positive


DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")


def _digest(path: Path) -> str:
    hash_ = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hash_.update(block)
    return hash_.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _require_frozen_v1(root: Path, dataset: str) -> dict:
    """They require a frozen, unchanged Stage 06 reference before exploring improvements."""
    folder = root / "reports" / "baselines" / "v1"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    relative = f"data/processed/{dataset}/benchmark/validation/summary.json"
    snapshot = folder / "summaries" / f"{dataset}.json"
    if (not snapshot.is_file()
            or _digest(snapshot) != manifest["source_sha256"][relative]):
        raise ValueError("Baseline v1 aggregate snapshot is missing or altered")
    return json.loads(snapshot.read_text(encoding="utf-8"))


def _targets_and_history(base: Path, cutoff: pd.Timestamp, users: list[str], dataset: str, stage3: dict):
    """They load held-out labels separately from pre-cutoff user histories."""
    chosen = pd.DataFrame({"user_id": users})
    with duckdb.connect(":memory:") as con:
        con.execute("SET TimeZone='UTC'")
        con.register("selected_users", chosen)
        observed = con.execute(
            """SELECT e.user_id, e.item_id FROM read_parquet(?) e
               INNER JOIN selected_users s USING (user_id)
               WHERE e.relevance_label = 1 GROUP BY 1, 2""",
            [str(base / "modeling" / "validation.parquet")],
        ).fetchall()
        history = con.execute(
            """SELECT e.user_id, e.item_id, e.event_type, e.event_value, e.timestamp
               FROM read_parquet(?) e
               INNER JOIN selected_users s USING (user_id)
               WHERE e.timestamp < ?""",
            [str(base / "events.parquet"), cutoff.to_pydatetime()],
        ).df()
        last_items = con.execute(
            """SELECT item_id, MAX(timestamp)
               FROM read_parquet(?) WHERE relevance_label = 1 GROUP BY item_id""",
            [str(base / "modeling" / "train.parquet")],
        ).fetchall()
        trained_users = {
            str(row[0]) for row in con.execute(
                "SELECT user_id FROM read_parquet(?)",
                [str(base / "modeling" / "train_user_counts.parquet")],
            ).fetchall()
        }
    targets = {user: set() for user in users}
    for user, item in observed:
        targets[str(user)].add(str(item))
    if any(not items for items in targets.values()):
        raise ValueError("Stage 05 cohort contains a user without positive validation targets")
    seen = {user: set() for user in users}
    positive = {user: set() for user in users}
    if dataset == "retailrocket":
        policy = stage3["feedback_policy"]
        if policy not in {"any_event", "transaction_only"}:
            raise ValueError("Unsupported implicit feedback policy")
    else:
        threshold = float(stage3["configuration"]["rating_positive_threshold"])
    for row in history.itertuples(index=False):
        u, item = str(row.user_id), str(row.item_id)
        if pd.Timestamp(row.timestamp) >= cutoff:
            raise AssertionError("Future interaction entered the retrieval profile")
        seen[u].add(item)
        is_positive = (
            (policy == "any_event" or row.event_type == "transaction")
            if dataset == "retailrocket"
            else row.event_type == "rating" and pd.notna(row.event_value)
                and float(row.event_value) >= threshold
        )
        if is_positive:
            positive[u].add(item)
    return targets, seen, positive, {str(item): pd.Timestamp(ts) for item, ts in last_items}, trained_users


def _save_artifacts(destination: Path, files: dict[str, pd.DataFrame], manifest: dict, overwrite: bool):
    """They publish a complete experiment after all computations succeed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Experiment output exists: {destination}; use --overwrite")
    with tempfile.TemporaryDirectory(prefix=".optimization-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        for name, frame in files.items():
            if name.endswith(".parquet"):
                frame.to_parquet(staged / name, index=False)
            else:
                frame.to_csv(staged / name, index=False)
        _write_json(staged / "manifest.json", manifest)
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(staged), str(destination))


def run_retrieval(root: Path, dataset: str, config, als_config: ALSConfig, overwrite: bool):
    """They evaluate fixed-depth, nested candidate pools on the EXACT Stage 05 cohort."""
    context = _validate_provenance(root, dataset)
    frozen = _require_frozen_v1(root, dataset)
    base = context["base"]
    idx = RetrievalIndex.load(context["retrieval_dir"])
    query_stats = pd.read_parquet(context["ranking"] / "user_metrics.parquet")
    users = query_stats.user_id.astype(str).tolist()
    if len(users) != len(set(users)) or len(users) > config.max_users:
        raise ValueError("Stage 05 cohort exceeds the Stage 07 user cap or contains duplicates")
    cutoff = pd.Timestamp(context["stage3"]["temporal_windows"]["train_end_utc"])
    targets, seen, positive, last_items, trained_users = _targets_and_history(
        base, cutoff, users, dataset, context["stage3"]
    )
    catalog = set(idx.item_ids)
    support = dict(zip(idx.item_ids, map(int, idx.popularity)))
    max_depth = max(config.pool_sizes)
    als_index = None
    als_fit = None
    if als_config.enabled:
        pairs = load_als_pairs(base / "modeling" / "train.parquet", als_config)
        start = perf_counter_ns()
        als_index = ALSRetriever.fit(pairs, als_config)
        als_fit = {**als_index.stats, "fit_seconds": (perf_counter_ns() - start) / 1e9}
        directory = root / "artifacts" / "optimization" / dataset / "als"
        if directory.exists() and not overwrite:
            raise FileExistsError(f"ALS index exists: {directory}; use --overwrite")
        if directory.exists():
            shutil.rmtree(directory)
        als_index.save(directory)

    # They calculate train-only item recency once instead of sorting
    # hundreds of thousands of items independently for every user.
    # A buffer of max_seen items guarantees enough unseen candidates.
    max_seen = max(len(seen[user]) for user in users)
    started = perf_counter_ns()
    recent_master = recent_popularity(
        support, last_items, cutoff, config.recency_half_life_days,
        min(len(support), max_depth + max_seen), set(),
    )
    recent_precompute_seconds = (perf_counter_ns() - started) / 1e9

    records = []
    for user in users:
        excluded = seen[user] if idx.config.seen_policy == "all" else set()
        times = {}
        t = perf_counter_ns()
        pop = idx.popularity_top(max_depth, excluded)
        times["popularity"] = (perf_counter_ns() - t) / 1e6
        t = perf_counter_ns()
        knn = idx.knn_top(positive[user], max_depth, excluded)
        times["knn"] = (perf_counter_ns() - t) / 1e6
        t = perf_counter_ns()
        recent = [(item, score) for item, score in recent_master
                  if item not in excluded][:max_depth]
        times["recent_popularity"] = (perf_counter_ns() - t) / 1e6
        als_ranking = None
        if als_index is not None:
            t = perf_counter_ns()
            als_ranking = als_index.recommend(positive[user], excluded, max_depth)
            times["als"] = (perf_counter_ns() - t) / 1e6
        variants = candidate_variants(pop, knn, recent, idx.config.rrf_constant, als_ranking)
        def fusion_elapsed(lists: dict) -> float:
            start_fusion = perf_counter_ns()
            fuse_rankings(lists, idx.config.rrf_constant)
            return (perf_counter_ns() - start_fusion) / 1e6
        # They independently time each fusion plan. Depth prefixes share
        # the full-depth source cost, and are NOT separate latency runs.
        costs = {
            "popularity": times["popularity"], "knn": times["knn"],
            "recent_popularity": times["recent_popularity"],
            "rrf_deep": (times["popularity"] + times["knn"]
                         + fusion_elapsed({"popularity": pop, "knn": knn})),
            "rrf_recent": (times["popularity"] + times["knn"] + times["recent_popularity"]
                           + fusion_elapsed({"popularity": pop, "knn": knn, "recent_popularity": recent})),
        }
        if als_ranking is not None:
            costs["als"] = times["als"]
            costs["rrf_als"] = (times["popularity"] + times["knn"] + times["als"]
                                + fusion_elapsed({"popularity": pop, "knn": knn, "als": als_ranking}))
            costs["rrf_recent_als"] = (sum(times.values())
                                       + fusion_elapsed({"popularity": pop, "knn": knn,
                                                         "recent_popularity": recent, "als": als_ranking}))
        records.extend(evaluate_prefixes(
            user, variants, targets[user], config.pool_sizes, config.top_k,
            trained_user=user in trained_users, positive_history_count=len(positive[user]),
            catalog=catalog, seen=seen[user], seen_policy=idx.config.seen_policy,
            generation_ms=costs,
        ))

    frame = pd.DataFrame(records)
    # They anchor paired comparisons to the EXISTING Stage 05/06 candidate pool.
    # v1 used shallow source lists; new K=200 deep fusion is NOT the same ranking.
    v1_budget = int(context["stage5"]["configuration"]["max_candidates"])
    if v1_budget not in config.pool_sizes:
        raise ValueError("Baseline v1 candidate budget must appear in pool_sizes")
    v1 = pd.DataFrame({
        "user_id": query_stats.user_id.astype(str), "method": "rrf_v1_original",
        "pool_size": v1_budget, "candidates": query_stats.candidates,
        "positive_targets": query_stats.targets,
        "candidate_hits": np.rint(query_stats.candidate_recall * query_stats.targets).astype(int),
        "candidate_recall": query_stats.candidate_recall,
        "ndcg_at_k": query_stats.rrf_ndcg_at_k,
        "trained_user": query_stats.user_id.astype(str).isin(trained_users),
        "has_positive_history": query_stats.user_id.astype(str).map(lambda user: bool(positive[user])),
    })
    paired = pd.concat([frame, v1], ignore_index=True, sort=False)
    comparison_rows = []
    for variant in sorted(frame.method.unique()):
        for metric in ("candidate_recall", "ndcg_at_k"):
            comparison_rows.append(paired_delta_ci(
                paired, "rrf_v1_original", variant, metric,
                v1_budget, config.paired_bootstrap_replicates, config.seed
            ))
    # They also evaluate fallback quality for users WITHOUT positive pre-window history.
    cohort_rows = []
    for (method, size, has_history), part in frame.groupby(
        ["method", "pool_size", "has_positive_history"], sort=True
    ):
        if len(part) < config.min_segment_users:
            continue
        cohort_rows.append({
            "method": method, "pool_size": int(size),
            "cohort": "positive_history" if has_history else "no_positive_history",
            "users": int(len(part)), "candidate_recall_micro": float(part.candidate_hits.sum() / part.positive_targets.sum()),
            "ndcg_at_10": float(part.ndcg_at_k.mean()),
            "user_coverage": float((part.candidates > 0).mean()),
        })
    summaries = summarize_retrieval(frame)
    manifest = {
        "dataset": dataset, "stage": "07_retrieval_optimization", "split": "validation",
        "cohort": "exact_saved_stage05_user_ids", "users": len(users),
        "candidate_depth_policy": "fixed_max_depth_then_nested_prefixes",
        "pool_sizes": list(config.pool_sizes), "top_k": config.top_k,
        "baseline_v1_candidate_recall": frozen["coverage"]["candidate_recall_micro"],
        "baseline_v1_rrf_ndcg": next(x["mean"] for x in frozen["model_metric_intervals"]
                                     if x["method"] == "rrf" and x["metric"] == "ndcg"),
        "als_fit": als_fit, "als_requested": als_config.enabled,
        "recent_popularity_precompute_seconds": recent_precompute_seconds,
        "code_scope": "retrieval sources fixed to training; profiles fixed at validation start",
        "latency_scope": "full-depth per-user source creation; NOT end-to-end per-pool latency",
        "limitations": [
            "All pool-size results are exploratory validation comparisons with no multiplicity claims.",
            "Item recency is computed from training positives only; new catalog items remain unreachable.",
            "ALS uses a support-filtered, resource-capped training subset and cannot recover items absent from its factor catalog.",
            "The original v1 candidate pool may differ at equal K because fusion depth changes.",
        ],
    }
    # They preserve non-ALS and ALS experiments in separate destinations.
    output = base / "optimization" / ("retrieval_als" if als_config.enabled else "retrieval")
    _save_artifacts(output, {
        "per_user.parquet": frame, "summary.csv": summaries,
        "paired_vs_v1.csv": pd.DataFrame(comparison_rows),
        "cold_start_segments.csv": pd.DataFrame(cohort_rows),
    }, manifest, overwrite)
    return summaries


def run_reranking_sensitivity(root: Path, dataset: str, config, overwrite: bool) -> pd.DataFrame:
    """They test ranking transfer under larger nested RRF pools WITHOUT retraining models."""
    context = _validate_provenance(root, dataset)
    _require_frozen_v1(root, dataset)
    idx = RetrievalIndex.load(context["retrieval_dir"])
    models = RankingModels.load(context["ranking_model_dir"])
    if config.top_k != models.config.top_k:
        raise ValueError("Stage 07 top_k differs from the fitted Stage 05 models")
    deep = RetrievalIndex(idx.item_ids, idx.popularity, idx.neighbors,
                          replace(idx.config, candidate_knn=max(config.pool_sizes),
                                  candidate_popularity=max(config.pool_sizes)), idx.fit_stats)
    data = context["base"]
    query_ids = set(pd.read_parquet(context["ranking"] / "user_metrics.parquet").user_id.astype(str))
    from scripts.run_ranking import _item_last_positive
    with duckdb.connect(":memory:") as con:
        con.execute("SET TimeZone='UTC'")
        item_last = _item_last_positive(con, data / "modeling" / "train.parquet")
        batch = build_query_batch(
            con=con, source=data / "events.parquet",
            targets_path=data / "modeling" / "validation.parquet",
            cutoff=pd.Timestamp(context["stage3"]["temporal_windows"]["train_end_utc"]),
            index=deep, dataset=dataset, modeling_manifest=context["stage3"],
            item_last_positive=item_last, max_users=config.max_rerank_users,
            max_candidates=max(config.pool_sizes), top_k=config.top_k,
            seed=models.config.seed,
        )
    if not set(batch.targets).issubset(query_ids):
        raise ValueError("Frozen-ranker sample differs from the saved Stage 05 validation cohort")
    if batch.features.empty:
        raise ValueError("Deep retrieval yielded no candidates to rank")
    rows = []
    for size in config.pool_sizes:
        subset = batch.features.loc[batch.features.retrieval_rank.le(size)].copy()
        # They measure one frozen model at a time. Features are
        # prepared outside timing; ordering and retrieval are excluded.
        X = subset[list(FEATURES)].astype("float64")
        scoring_ms = {}
        for name, estimator in models.estimators.items():
            t = perf_counter_ns()
            values = (estimator.predict(X) if name == "lambdamart"
                      else estimator.predict_proba(X)[:, 1])
            scoring_ms[name] = (perf_counter_ns() - t) / 1e6
            subset[name] = np.asarray(values, dtype=float)
        groups = {str(user): data for user, data in subset.groupby("user_id", sort=False)}
        for user, relevant in batch.targets.items():
            group = groups.get(user, subset.iloc[:0])
            base_order = group.sort_values(["retrieval_rank", "item_id"], kind="mergesort")
            count = len(set(base_order.item_id.astype(str)) & relevant)
            for model in ("rrf", *models.estimators):
                ranked = base_order if model == "rrf" else group.sort_values(
                    [model, "item_id"], ascending=[False, True], kind="mergesort"
                )
                quality = observed_metrics(ranked.item_id.astype(str).tolist(), relevant, config.top_k)
                rows.append({
                    "user_id": str(user), "pool_size": size, "method": model,
                    "candidate_recall": count / len(relevant),
                    "ndcg_at_10": quality["ndcg_at_k"],
                    "recall_at_10": quality["recall_at_k"],
                    "model_scoring_batch_ms": scoring_ms.get(model, float("nan")),
                    "batch_candidate_rows": len(subset),
                })
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["pool_size", "method"], as_index=False).agg(
        users=("user_id", "nunique"), candidate_recall_macro=("candidate_recall", "mean"),
        ndcg_at_10=("ndcg_at_10", "mean"), recall_at_10=("recall_at_10", "mean"),
        model_scoring_batch_ms=("model_scoring_batch_ms", "median"),
        batch_candidate_rows=("batch_candidate_rows", "max"),
    )
    _save_artifacts(context["base"] / "optimization" / "reranking_sensitivity", {
        "per_user.parquet": frame, "summary.csv": summary,
    }, {
        "dataset": dataset, "split": "validation", "users": len(batch.targets),
        "experiment": "frozen_stage05_ranker_transfer_to_deeper_nested_rrf_pools",
        "max_pool_depth": max(config.pool_sizes),
        "important": "Rankers were trained on their original pool distribution; large-pool results are exploratory and may be out-of-distribution.",
        "cost_scope": "per-method batch scoring only; excludes retrieval, feature construction, ordering and I/O",
    }, overwrite)
    return summary


def run_ablations(root: Path, dataset: str, ablation_cfg: dict, hyper_cfg: dict, overwrite: bool) -> pd.DataFrame:
    """They refit all three rankers in the ORIGINAL inner fold after each feature-group removal."""
    context = _validate_provenance(root, dataset)
    frozen = _require_frozen_v1(root, dataset)
    data = context["base"]
    fitted = RankingModels.load(context["ranking_model_dir"])
    rank_cfg = fitted.config
    max_train = int(ablation_cfg.get("max_train_users", rank_cfg.max_train_users))
    max_val = int(ablation_cfg.get("max_validation_users", rank_cfg.max_eval_users))
    if max_train != rank_cfg.max_train_users or max_val != rank_cfg.max_eval_users:
        raise ValueError("To preserve identical cohorts, ablation user caps must match the Stage 05 configuration")
    original_idx = RetrievalIndex.load(context["retrieval_dir"])
    if original_idx.config.final_k != rank_cfg.top_k:
        raise ValueError("Ranking and retrieval metric cutoffs disagree")
    source = data / "events.parquet"
    outer_end = pd.Timestamp(context["stage3"]["temporal_windows"]["train_end_utc"])
    original_modeling = ModelingConfig(**context["stage3"]["configuration"])
    projection = feedback_projection(dataset, original_modeling)
    with tempfile.TemporaryDirectory(prefix=".ablation-fold-", dir=data) as tmp:
        temp = Path(tmp)
        with duckdb.connect(":memory:") as con:
            con.execute("SET TimeZone='UTC'")
            inner = con.execute(
                "SELECT QUANTILE_DISC(timestamp, ?) FROM read_parquet(?) WHERE timestamp < ?",
                [rank_cfg.inner_history_fraction, str(source), outer_end.to_pydatetime()],
            ).fetchone()[0]
            inner = pd.Timestamp(inner)
            if inner >= outer_end:
                raise ValueError("Internal training holdout is empty")
            # They enforce the exact predeclared Stage 05 inner cutoff.
            expected = pd.Timestamp(context["stage5"]["inner_history_end_utc"])
            if inner != expected:
                raise ValueError("The Stage 05 inner fold changed: feature ablation is not comparable")
            early, future = temp / "inner_history.parquet", temp / "inner_targets.parquet"
            _copy_labeled_window(con, source, early, projection, None, inner)
            _copy_labeled_window(con, source, future, projection, inner, outer_end)
            eligible, support = filter_train_by_support(con, early, temp, original_modeling)
            inner_index = _fit_index(con, eligible, original_idx.config)
            inner_item_last = _item_last_positive(con, eligible)
            outer_item_last = _item_last_positive(con, data / "modeling" / "train.parquet")
            train_batch = build_query_batch(
                con=con, source=source, targets_path=future, cutoff=inner,
                index=inner_index, dataset=dataset, modeling_manifest=context["stage3"],
                item_last_positive=inner_item_last, max_users=rank_cfg.max_train_users,
                max_candidates=rank_cfg.max_candidates, top_k=rank_cfg.top_k, seed=rank_cfg.seed,
            )
            validation_batch = build_query_batch(
                con=con, source=source, targets_path=data / "modeling" / "validation.parquet",
                cutoff=outer_end, index=original_idx, dataset=dataset,
                modeling_manifest=context["stage3"], item_last_positive=outer_item_last,
                max_users=rank_cfg.max_eval_users, max_candidates=rank_cfg.max_candidates,
                top_k=rank_cfg.top_k, seed=rank_cfg.seed,
            )
    saved_users = set(pd.read_parquet(context["ranking"] / "user_metrics.parquet").user_id.astype(str))
    if set(validation_batch.targets) != saved_users:
        raise ValueError("Ablation validation cohort differs from the original Stage 05 benchmark")
    diagnostics = group_diagnostics(train_batch.features)
    results, user_rows = [], {}
    for omit in (None, *FEATURE_GROUPS):
        name = "all_features" if omit is None else f"without_{omit}"
        training = mask_features(train_batch.features, omit)
        validation = mask_features(validation_batch.features, omit)
        from recsys.features import QueryBatch
        evaluated = QueryBatch(
            features=validation, query_statistics=validation_batch.query_statistics,
            targets=validation_batch.targets, selected_users=validation_batch.selected_users,
            population_positive_users=validation_batch.population_positive_users,
        )
        t = perf_counter_ns()
        models, fit_stats = RankingModels.fit(training, rank_cfg)
        training_sec = (perf_counter_ns() - t) / 1e9
        metrics, per_user, _ = evaluate_models(evaluated, models)
        user_rows[name] = per_user.set_index("user_id")
        for model in models.estimators:
            results.append({
                "ablation": name, "model": model,
                "ndcg_at_10": metrics["ranking_metrics_macro"][f"{model}_ndcg_at_k"],
                "recall_at_10": metrics["ranking_metrics_macro"][f"{model}_recall_at_k"],
                "train_seconds_all_three_models": training_sec,
                "informative_train_groups": fit_stats["informative_groups"],
            })
    output = pd.DataFrame(results)
    full = output.query("ablation == 'all_features'").set_index("model")["ndcg_at_10"]
    v1_reference = {
        entry["method"]: float(entry["mean"])
        for entry in frozen["model_metric_intervals"]
        if entry["metric"] == "ndcg"
    }
    reproducibility = {
        model: {
            "stage05_v1_ndcg": v1_reference[model],
            "stage07_full_refit_ndcg": float(full[model]),
            "absolute_drift": float(abs(full[model] - v1_reference[model])),
        }
        for model in fitted.estimators
    }
    # They report, rather than conceal, differences introduced by
    # retraining the nominally identical full-feature control.
    output["delta_vs_refit_full"] = output.apply(
        lambda row: row.ndcg_at_10 - full[row.model], axis=1
    )
    comparisons = []
    for name, user_frame in user_rows.items():
        if name == "all_features":
            continue
        for model in fitted.estimators:
            col = f"{model}_ndcg_at_k"
            left = user_rows["all_features"][col]
            right = user_frame[col].reindex(left.index)
            if right.isna().any():
                raise ValueError("Ablation queries differ from the full control")
            diffs = right.to_numpy() - left.to_numpy()
            rng = np.random.default_rng(rank_cfg.seed)
            boots = [float(diffs[rng.integers(0, len(diffs), len(diffs))].mean())
                     for _ in range(1000)]
            comparisons.append({
                "ablation": name, "model": model,
                "delta_ndcg": float(diffs.mean()), "ci_low": float(np.quantile(boots, .025)),
                "ci_high": float(np.quantile(boots, .975)),
                "users": len(diffs), "scope": "descriptive_exploratory_paired_bootstrap",
            })
    # They evaluate a SMALL, predeclared LambdaMART grid without modifying
    # the chronological fold, candidates, or validation user cohort.
    hyper_rows = []
    if hyper_cfg.get("enabled", True):
        import lightgbm as lgb
        hyper_keys = {"enabled", "lambdamart_num_leaves", "lambdamart_min_child_samples"}
        if set(hyper_cfg) - hyper_keys:
            raise ValueError("Unrecognized hyperparameter grid configuration")
        leaves = hyper_cfg.get("lambdamart_num_leaves", [7, 15, 31])
        minimums = hyper_cfg.get("lambdamart_min_child_samples", [5, 10, 30])
        if len(leaves) * len(minimums) > 12:
            raise ValueError("The exploratory LambdaMART grid is limited to 12 settings")
        train_rows, groups, _ = informative_training_groups(train_batch.features)
        X_train = train_rows[list(FEATURES)].astype("float64")
        y_train = train_rows.label.astype(int).to_numpy()
        full_users = user_rows["all_features"]
        for num_leaves in leaves:
            for min_child_samples in minimums:
                t = perf_counter_ns()
                model = lgb.LGBMRanker(
                    objective="lambdarank", metric="ndcg", label_gain=[0, 1],
                    lambdarank_truncation_level=rank_cfg.top_k + 3,
                    n_estimators=rank_cfg.n_estimators, learning_rate=rank_cfg.learning_rate,
                    num_leaves=int(num_leaves), min_child_samples=int(min_child_samples),
                    random_state=rank_cfg.seed, n_jobs=rank_cfg.n_jobs, verbosity=-1,
                )
                model.fit(X_train, y_train, group=groups)
                train_s = (perf_counter_ns() - t) / 1e9
                report, metrics_by_user, _ = evaluate_models(
                    validation_batch,
                    RankingModels({"lambdamart": model}, rank_cfg),
                )
                m = metrics_by_user.set_index("user_id")["lambdamart_ndcg_at_k"]
                reference = full_users["lambdamart_ndcg_at_k"].reindex(m.index)
                diffs = (m - reference).to_numpy()
                if not np.isfinite(diffs).all():
                    raise ValueError("Missing paired users in hyperparameter sensitivity")
                hyper_rows.append({
                    "num_leaves": int(num_leaves), "min_child_samples": int(min_child_samples),
                    "ndcg_at_10": report["ranking_metrics_macro"]["lambdamart_ndcg_at_k"],
                    "delta_vs_full_refit": float(diffs.mean()), "train_seconds": train_s,
                    "queries": len(m),
                })

    manifest = {
        "dataset": dataset, "experiment": "retrained_group_feature_ablation",
        "inner_history_end_utc": inner.isoformat(), "outer_train_end_utc": outer_end.isoformat(),
        "features_groups": {key: list(value) for key, value in FEATURE_GROUPS.items()},
        "hyperparameter_grid": hyper_cfg,
        "train_group_diagnostics": diagnostics, "support_filter": support,
        "full_feature_control_reproduction": reproducibility,
        "training_queries": train_batch.selected_users, "validation_queries": validation_batch.selected_users,
        "full_control": "retrained_with_all_features_on_same_inner_fold",
        "limitations": ["All ablations are explored on validation; interval comparisons are descriptive and unadjusted.",
                        "The zeroed feature groups are retrained, not masked only during inference.",
                        "The candidate pool stays fixed, separating feature effects from retrieval changes."],
    }
    _save_artifacts(data / "optimization" / "ablations", {
        "summary.csv": output, "paired_deltas.csv": pd.DataFrame(comparisons),
        "training_diagnostics.csv": pd.DataFrame([diagnostics]),
        "lambda_hyperparameter_sensitivity.csv": pd.DataFrame(hyper_rows, columns=[
            "num_leaves", "min_child_samples", "ndcg_at_10",
            "delta_vs_full_refit", "train_seconds", "queries",
        ]),
    }, manifest, overwrite)
    return output


def write_report(root: Path, dataset: str):
    """They publish aggregate exploratory evidence without individual user histories."""
    directory = root / "data" / "processed" / dataset / "optimization"
    path = root / "reports" / "optimization" / f"{dataset}_validation.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Stage 07 — {dataset} (validation)", "",
             "Exploratory sensitivity and ablation results; Baseline v1 is preserved separately.", "",
             "All candidate rankings use fixed pre-validation history. No final-test data enter these analyses.", ""]
    for branch, caption in (("retrieval", "Candidate-source and pool-size sensitivity"),
                            ("retrieval_als", "Candidate sensitivity with optional ALS"),
                            ("reranking_sensitivity", "Frozen-ranker depth sensitivity"),
                            ("ablations", "Retrained feature-group ablations")):
        file = directory / branch / "summary.csv"
        if file.is_file():
            frame = pd.read_csv(file)
            lines.extend([f"## {caption}", "", "```text", frame.round(5).to_string(index=False), "```", ""])
    hyper = directory / "ablations" / "lambda_hyperparameter_sensitivity.csv"
    if hyper.is_file():
        frame = pd.read_csv(hyper)
        if not frame.empty:
            lines.extend(["## LambdaMART hyperparameter sensitivity", "", "```text",
                          frame.round(5).to_string(index=False), "```", ""])
    lines.extend([
        "## Interpretation guardrails", "",
        "- Pool sizes are nested prefixes of rankings constructed with the same maximum source depth.",
        "- Plain RRF NDCG@10 is expected to remain constant for budgets above K; oracle NDCG is a label-derived ceiling.",
        "- Frozen-ranker deep-pool results can be out-of-distribution because the ranker was trained on smaller candidate sets.",
        "- ALS, when enabled, is trained on a bounded subset and its catalog coverage is documented.",
        "- Ablations are retrained using the original inner chronological fold.",
        "- All comparisons are exploratory and do not establish superiority under repeated experiment selection.",
        "- The final held-out test remains untouched.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, default=Path("configs/optimization.toml"))
    parser.add_argument("--experiment", choices=("retrieval", "reranking", "ablation", "all"), default="retrieval")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    path = args.config if args.config.is_absolute() else root / args.config
    config, als_data, ablation_cfg, hyper_cfg = load_optimization_config(path)
    als = ALSConfig.from_dict(als_data)
    if args.experiment in ("retrieval", "all"):
        print(run_retrieval(root, args.dataset, config, als, args.overwrite).to_string(index=False))
    if args.experiment in ("reranking", "all"):
        print(run_reranking_sensitivity(root, args.dataset, config, args.overwrite).to_string(index=False))
    if args.experiment in ("ablation", "all"):
        if not ablation_cfg.get("enabled", True):
            raise ValueError("Ablation experiment disabled in config")
        print(run_ablations(root, args.dataset, ablation_cfg, hyper_cfg, args.overwrite).to_string(index=False))
    print(f"Report: {write_report(root, args.dataset)}")


if __name__ == "__main__":
    main()
