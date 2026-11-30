"""Archive aggregate stage of "Evaluation and Statistical Analysis" results and fingerprints before optimization begins."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")
SOURCE_CODE = (
    "src/recsys/preprocessing.py", "src/recsys/splitting.py",
    "src/recsys/retrieval.py", "src/recsys/candidates.py",
    "src/recsys/features.py", "src/recsys/ranking.py",
    "src/recsys/evaluation.py", "src/recsys/experiments.py",
    "scripts/prepare_modeling.py", "scripts/run_retrieval.py",
    "scripts/run_ranking.py", "scripts/benchmark.py",
)
CONFIGS = tuple(f"configs/{name}.toml" for name in (
    "modeling", "retrieval", "ranking", "evaluation"
))


def fingerprint(path: Path) -> str:
    """They hash the complete bytes without loading large files into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_sources(root: Path) -> list[str]:
    """They identify the reproducible code, configuration, and aggregate results."""
    result = list(SOURCE_CODE) + list(CONFIGS)
    for dataset in DATASETS:
        result.extend([
            f"data/processed/{dataset}/benchmark/validation/summary.json",
            f"reports/benchmark/{dataset}_validation.md",
            f"artifacts/retrieval/{dataset}/fit_manifest.json",
            f"artifacts/ranking/{dataset}/fit_summary.json",
        ])
    return result


def freeze(root: Path) -> Path:
    """They preserve a write-once Baseline v1 snapshot with no individual user data."""
    root = root.resolve()
    destination = root / "reports" / "baselines" / "v1"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite immutable baseline: {destination}")
    paths = baseline_sources(root)
    missing = [p for p in paths if not (root / p).is_file()]
    if missing:
        raise FileNotFoundError(f"Freeze prerequisites missing: {missing}")

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root,
        text=True, capture_output=True, check=False,
    )
    sha = revision.stdout.strip() if revision.returncode == 0 else None
    manifest = {
        "baseline": "v1", "git_revision_before_snapshot": sha,
        "immutable": True, "datasets": list(DATASETS),
        "source_sha256": {name: fingerprint(root / name) for name in paths},
        "notes": [
            "Only aggregate reports, configuration copies and fingerprints are archived.",
            "Full user-level records, model binaries and raw datasets are NOT committed.",
            "A git commit/tag is required to recover executable source at this revision.",
            "Future optimization results must retain their own separate configuration.",
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix=".baseline-v1-", dir=destination.parent) as temp:
        staged = Path(temp) / "v1"
        (staged / "configs").mkdir(parents=True)
        (staged / "summaries").mkdir(parents=True)
        for path in CONFIGS:
            shutil.copy2(root / path, staged / "configs" / Path(path).name)
        for dataset in DATASETS:
            current = root / "data" / "processed" / dataset / "benchmark" / "validation" / "summary.json"
            shutil.copy2(current, staged / "summaries" / f"{dataset}.json")
            report = json.loads(current.read_text(encoding="utf-8"))
            comparisons = {x["method"]: x for x in report["paired_comparisons_vs_rrf"]}
            latencies = {x["method"]: x for x in report.get("latency", [])}
            for metric in report["model_metric_intervals"]:
                if metric["metric"] != "ndcg":
                    continue
                method = metric["method"]
                rows.append({
                    "dataset": dataset, "model": method,
                    "ndcg_at_10": metric["mean"],
                    "ndcg_ci_low": metric["ci_low"],
                    "ndcg_ci_high": metric["ci_high"],
                    "candidate_recall": report["coverage"]["candidate_recall_micro"],
                    "target_catalog_coverage": report["coverage"]["target_catalog_coverage"],
                    "users": report["coverage"]["evaluated_users"],
                    "delta_ndcg_vs_rrf": comparisons.get(method, {}).get("mean_difference"),
                    "holm_p": comparisons.get(method, {}).get("p_value_holm"),
                    "rerank_p95_ms": latencies.get(method, {}).get("p95_ms"),
                })
        with (staged / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (staged / "README.md").write_text(
            "# Baseline v1 — Frozen external-validation results\n\n"
            "This directory preserves the original Stage 06 aggregate results, "
            "model comparisons and configuration snapshots before Stage 07 experiments.\n\n"
            "It contains no user-level interaction data. `manifest.json` records "
            "source SHA-256 fingerprints and the previous Git revision; `metrics.csv` "
            "is a compact 3-dataset leaderboard.\n\n"
            "**Validation only:** test sets are not included. "
            "Later ablation and retrieval variants are exploratory and are not "
            "retrospectively incorporated into this baseline.\n",
            encoding="utf-8",
        )
        staged.rename(destination)
    return destination


def verify(root: Path) -> dict:
    """They verify both archived snapshots and the unchanged source files."""
    root = root.resolve()
    folder = root / "reports" / "baselines" / "v1"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    changes = [
        path for path, expected in manifest["source_sha256"].items()
        if not (root / path).is_file() or fingerprint(root / path) != expected
    ]
    snapshots = []
    for dataset in DATASETS:
        path = folder / "summaries" / f"{dataset}.json"
        origin = f"data/processed/{dataset}/benchmark/validation/summary.json"
        if not path.is_file() or fingerprint(path) != manifest["source_sha256"][origin]:
            snapshots.append(str(path))
    for src in CONFIGS:
        path = folder / "configs" / Path(src).name
        if not path.is_file() or fingerprint(path) != manifest["source_sha256"][src]:
            snapshots.append(str(path))
    return {"archived_snapshot_valid": not snapshots,
            "current_repository_matches_v1": not changes,
            "changed_sources": changes, "corrupt_snapshots": snapshots}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify(args.project_root)
        print(json.dumps(result, indent=2))
        if not result["archived_snapshot_valid"]:
            raise SystemExit(1)
    else:
        print(f"Frozen baseline: {freeze(args.project_root)}")


if __name__ == "__main__":
    main()
