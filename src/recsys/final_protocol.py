"""Validation-only model selection and a write-once, frozen-snapshot test protocol.

No function except ``load_test_targets`` may inspect final-test Parquet rows.
The final test uses the original Stage 03 training-cutoff retrieval and ranking
artifacts: it deliberately DOES NOT refit on validation or update user histories.
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tomllib
from typing import Any

import numpy as np
import pandas as pd

DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")
METHODS = ("rrf", "logistic", "lightgbm_classifier", "lambdamart")
LOCK_REL = "reports/final/selection.lock.json"
TAG = "final-selection-v1"
SOURCE_FILES = (
    "src/recsys/final_protocol.py",
    "scripts/final_evaluation.py",
    "src/recsys/inference.py",
    "src/recsys/serving.py",
    "src/recsys/candidates.py",
    "src/recsys/features.py",
    "src/recsys/retrieval.py",
    "src/recsys/ranking.py",
    "src/recsys/evaluation.py",
    "configs/final_evaluation.toml",
    "configs/serving.toml",
    "pyproject.toml",
)


def file_sha(path: Path) -> str:
    """They stream file bytes to avoid loading large artifact files into RAM."""
    digest = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def write_json_exclusive(path: Path, document: dict) -> None:
    """They fail rather than silently replacing a decision or test receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_config(path: Path) -> dict:
    """They validate the final protocol before any test-set access."""
    with path.open("rb") as stream:
        cfg = tomllib.load(stream).get("final", {})
    allowed = {"top_k", "users_per_dataset", "seed", "bootstrap_replicates",
               "selection_alpha", "min_segment_users"}
    if set(cfg) - allowed:
        raise ValueError(f"Unknown final protocol keys: {sorted(set(cfg) - allowed)}")
    cfg = {
        "top_k": int(cfg.get("top_k", 10)),
        "users_per_dataset": int(cfg.get("users_per_dataset", 1000)),
        "seed": int(cfg.get("seed", 42)),
        "bootstrap_replicates": int(cfg.get("bootstrap_replicates", 2000)),
        "selection_alpha": float(cfg.get("selection_alpha", .05)),
        "min_segment_users": int(cfg.get("min_segment_users", 30)),
    }
    if not (cfg["top_k"] == 10 and cfg["users_per_dataset"] >= 2 and
            cfg["bootstrap_replicates"] >= 100 and
            cfg["min_segment_users"] >= 2 and
            0 < cfg["selection_alpha"] < 1):
        raise ValueError("Invalid final evaluation configuration")
    return cfg


def select_from_validation(summary: dict, alpha: float) -> dict:
    """They promote a ranker only for a positive Holm-adjusted NDCG difference.

    This conservative rule excludes exploratory Stage 07 configurations.
    """
    if summary.get("split") != "validation":
        raise ValueError("Selection source must be external validation")
    evidence = [x for x in summary["paired_comparisons_vs_rrf"]
                if x.get("metric") == "ndcg" and x.get("method") in METHODS[1:]]
    if len(evidence) != 3 or len({x["method"] for x in evidence}) != 3:
        raise ValueError("Expected all three predeclared RRF comparisons")
    eligible = [x for x in evidence if
                float(x["mean_difference"]) > 0 and
                float(x["ci_low"]) > 0 and
                float(x["p_value_holm"]) < alpha]
    winner = max(eligible, key=lambda x: (x["mean_difference"], x["method"])) if eligible else None
    method = winner["method"] if winner else "rrf"
    ndcg_row = next((x for x in summary["model_metric_intervals"]
                     if x.get("method") == method and x.get("metric") == "ndcg"), None)
    if ndcg_row is None:
        raise ValueError(f"Missing validation NDCG for {method}")
    return {
        "method": method, "validation_ndcg_at_10": float(ndcg_row["mean"]),
        "selection_reason": ("positive_Holm_adjusted_paired_gain" if winner else
                             "no_supported_supervised_improvement_over_rrf"),
        "selection_adjusted_p": float(winner["p_value_holm"]) if winner else None,
        "stage07_variants_eligible": False,
    }


def prepare_lock(root: Path, config_file: Path) -> dict:
    """They read ONLY frozen validation summaries and frozen serving metadata."""
    cfg = read_config(config_file)
    if cfg["top_k"] != 10:
        raise ValueError("Final K must equal Stage 06 primary metric K=10")
    hashes = {}
    selection = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[relative] = file_sha(path)
    baseline = root / "reports/baselines/v1/manifest.json"
    if not baseline.is_file():
        raise FileNotFoundError("Freeze Baseline v1 before final selection")
    hashes[str(baseline.relative_to(root))] = file_sha(baseline)
    frozen_manifest = json.loads(baseline.read_text(encoding="utf-8"))
    if frozen_manifest.get("baseline") != "v1":
        raise ValueError("Baseline v1 manifest is not the expected frozen reference")
    runtime_lock = root / "requirements-serving-lock.txt"
    if runtime_lock.is_file():
        hashes["requirements-serving-lock.txt"] = file_sha(runtime_lock)
    for dataset in DATASETS:
        src = root / f"reports/baselines/v1/summaries/{dataset}.json"
        bundle = root / f"artifacts/serving/{dataset}/bundle.json"
        for name, path in ((f"reports/baselines/v1/summaries/{dataset}.json", src),
                           (f"artifacts/serving/{dataset}/bundle.json", bundle)):
            if not path.is_file():
                raise FileNotFoundError(path)
            hashes[name] = file_sha(path)
        report = json.loads(src.read_text(encoding="utf-8"))
        if report.get("dataset") != dataset or report.get("evaluation", {}).get("k") != cfg["top_k"]:
            raise ValueError("Validation source dataset/K mismatch")
        frozen_src = f"data/processed/{dataset}/benchmark/validation/summary.json"
        if frozen_manifest.get("source_sha256", {}).get(frozen_src) != file_sha(src):
            raise ValueError(f"Frozen Baseline v1 summary does not match its original hash: {dataset}")
        bundle_spec = json.loads(bundle.read_text(encoding="utf-8"))
        if bundle_spec.get("dataset") != dataset:
            raise ValueError("Serving dataset mismatch")
        # They hash EACH saved artifact, not just the bundle descriptor.
        for rel in bundle_spec["files_sha256"]:
            path = root / "artifacts/serving" / dataset / rel
            if not path.is_file():
                raise FileNotFoundError(path)
            key = f"artifacts/serving/{dataset}/{rel}"
            actual = file_sha(path)
            if actual != bundle_spec["files_sha256"][rel]:
                raise ValueError(f"Stale bundle artifact: {key}")
            hashes[key] = actual
        selection[dataset] = {
            **select_from_validation(report, cfg["selection_alpha"]),
            "bundle_cutoff_utc": bundle_spec["cutoff_utc"],
            "candidate_budget": 200,  # Checked by ModelRegistry in preflight.
        }
    return {
        "schema_version": 1,
        "selection_source": "immutable_Stage06_Baseline_v1_validation_only",
        "evaluation_policy": "frozen_original_train_cutoff_no_refit_no_validation_history",
        "test_selection": "sha256_seeded_positive_test_users_selected_after_release_only",
        "config": cfg, "choices": selection,
        "input_sha256": hashes,
        "test_labels_consulted": False,
    }


def verify_lock(root: Path, lock: dict, *, tagged: bool) -> None:
    """They verify frozen code/models without opening or hashing test files."""
    if lock.get("test_labels_consulted") is not False:
        raise ValueError("Selection lock is not validation-only")
    if set(lock.get("choices", {})) != set(DATASETS):
        raise ValueError("Selection must cover all datasets")
    for name, expected in lock["input_sha256"].items():
        path = root / name
        if not path.is_file() or file_sha(path) != expected:
            raise ValueError(f"Locked file changed: {name}")
    for dataset, choice in lock["choices"].items():
        spec = json.loads((root / f"artifacts/serving/{dataset}/bundle.json").read_text(encoding="utf-8"))
        if spec["cutoff_utc"] != choice["bundle_cutoff_utc"]:
            raise ValueError("Serving cutoff changed after selection")
        if choice["method"] not in METHODS:
            raise ValueError("Unknown selected method")
        # Files may exist, but neither preflight nor select may read their contents.
        if not (root / f"data/processed/{dataset}/modeling/test.parquet").is_file():
            raise FileNotFoundError(f"Missing test partition for {dataset}")
    if tagged:
        # They require a committed, reviewable selection BEFORE the release.
        result = subprocess.run(
            ["git", "show", f"{TAG}:{LOCK_REL}"],
            cwd=root, capture_output=True, check=False,
        )
        if result.returncode != 0 or result.stdout != (root / LOCK_REL).read_bytes():
            raise ValueError(f"Commit and tag the frozen lock as {TAG} before final release")






def load_test_targets(
    test_file: Path,
    count: int,
    seed: int,
) -> dict[str, set[str]]:
    """Select deterministic positive-target users after final-test authorization."""

    import duckdb  # They import DuckDB only within the authorized test path.

    if count < 1:
        raise ValueError("Requested test-user count must be positive")

    with duckdb.connect(":memory:") as db:

        # They first identify users with at least one observed-positive
        # target, removing duplicates before deterministic sampling.
        #
        # The CTE separates deduplication from the ORDER BY expression,
        # avoiding DuckDB aggregation binding errors.
        users = db.execute(
            """
            WITH eligible_users AS (
                SELECT DISTINCT
                    CAST(user_id AS VARCHAR) AS user_id
                FROM read_parquet(?)
                WHERE relevance_label = 1
                  AND user_id IS NOT NULL
                  AND item_id IS NOT NULL
            )
            SELECT user_id
            FROM eligible_users
            ORDER BY md5(user_id || ?), user_id
            LIMIT ?
            """,
            [
                str(test_file),
                f":{seed}",
                count,
            ],
        ).fetchall()

        ids = [str(row[0]) for row in users]

        if not ids:
            raise ValueError("No positive-target test users")

        # They register only the sampled identifiers to restrict
        # the subsequent target extraction to the evaluation cohort.
        db.register(
            "sampled_users",
            pd.DataFrame({"user_id": ids}),
        )

        # They collect distinct positive items for each sampled user.
        # No negative or unlabeled interaction becomes a target.
        rows = db.execute(
            """
            SELECT
                CAST(t.user_id AS VARCHAR),
                CAST(t.item_id AS VARCHAR)
            FROM read_parquet(?) AS t
            JOIN sampled_users AS s
              ON CAST(t.user_id AS VARCHAR) = s.user_id
            WHERE t.relevance_label = 1
              AND t.item_id IS NOT NULL
            GROUP BY 1, 2
            """,
            [str(test_file)],
        ).fetchall()

    targets = {user: set() for user in ids}

    for user, item in rows:
        targets[user].add(item)

    if any(not positives for positives in targets.values()):
        raise AssertionError(
            "A selected user has no test-positive targets"
        )

    return targets




def bootstrap_ci(values: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    """They resample users for fixed-model marginal uncertainty, not retraining variance."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires finite, nonempty observations")
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions)
    for i in range(repetitions):
        means[i] = values[rng.integers(0, len(values), len(values))].mean()
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def evaluate_dataset(engine: Any, targets: dict[str, set[str]], config: dict) -> tuple[dict, pd.DataFrame]:
    """They score a locked method on ALL sampled users, including zero-candidate users."""
    from recsys.candidates import generate_candidates
    from recsys.evaluation import topk_metrics

    method = config["method"]
    k = int(config["top_k"])
    catalog = set(map(str, engine.index.item_ids))
    rows = []
    for user, relevant in targets.items():
        profile = engine.history.user(user)
        retrieved = generate_candidates(
            engine.index, set(profile.positive), set(profile.seen), engine.index.config
        )
        pool = retrieved.rows[:engine.candidate_budget]
        candidate_ids = {str(x["item_id"]) for x in pool}
        if len(candidate_ids) != len(pool):
            raise ValueError("Duplicate retrieved candidates")
        predicted = engine.recommend(user_id=user, model=method, top_k=k)
        ranked = [str(x["item_id"]) for x in predicted["recommendations"]]
        if int(predicted["candidate_count"]) != len(candidate_ids):
            raise ValueError("Served candidate count does not match the retrieval index")
        if not set(ranked).issubset(candidate_ids):
            raise ValueError("A recommendation was not present in the candidate pool")
        measures = topk_metrics(ranked, relevant, k)
        rows.append({
            "user_id": user, "positive_targets": len(relevant),
            "catalog_target_count": len(relevant & catalog),
            "candidate_hits": len(relevant & candidate_ids),
            "candidates": len(candidate_ids), "user_known": profile.known,
            "positive_history": bool(profile.positive),
            "fallback": predicted["fallback_reason"] is not None,
            "ndcg": float(measures["ndcg"]),
            "map": float(measures["map"]),
            "recall": float(measures["recall"]),
            "observed_precision": float(measures["observed_precision"]),
        })
    frame = pd.DataFrame(rows)
    if frame.user_id.duplicated().any():
        raise AssertionError("Repeated test user in macro evaluation")
    stats = {}
    for key in ("ndcg", "map", "recall", "observed_precision"):
        vals = frame[key].to_numpy(float)
        low, high = bootstrap_ci(vals, config["bootstrap_replicates"], config["seed"])
        stats[key] = {"mean": float(vals.mean()), "ci_low": low, "ci_high": high}
    summary = {
        "method": method, "top_k": k, "users": len(frame),
        "metrics": stats,
        "candidate_recall_micro": float(frame.candidate_hits.sum() / frame.positive_targets.sum()),
        "target_catalog_coverage": float(frame.catalog_target_count.sum() / frame.positive_targets.sum()),
        "user_coverage": float((frame.candidates > 0).mean()),
        "fallback_rate": float(frame.fallback.mean()),
        "segments": {},
        "protocol": "frozen_original_train_cutoff_no_refit",
    }
    for column in ("user_known", "positive_history"):
        for value, group in frame.groupby(column):
            if len(group) < config["min_segment_users"]:
                continue
            summary["segments"][f"{column}={str(bool(value)).lower()}"] = {
                "users": int(len(group)),
                "ndcg_at_10": float(group.ndcg.mean()),
                "candidate_recall_micro": float(group.candidate_hits.sum() / group.positive_targets.sum()),
                "fallback_rate": float(group.fallback.mean()),
            }
    return summary, frame


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
