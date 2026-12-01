"""Plot published Stage 09 aggregates only; never open private test Parquet rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")


def plot_serving(root: Path) -> int:
    path = root / "reports/serving/load_test.json"
    if not path.exists():
        return 0
    report = json.loads(path.read_text(encoding="utf-8"))
    output = root / "reports/serving/figures"
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for dataset in DATASETS:
        rows = [x for x in report["results"] if x["dataset"] == dataset]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 4.25))
        for method in sorted({x["method"] for x in rows}):
            data = sorted((r for r in rows if r["method"] == method),
                          key=lambda x: x["measurements"]["concurrency"])
            xs = [r["measurements"]["concurrency"] for r in data]
            ys = [r["measurements"]["client_http_latency_ms"]["p95"] for r in data]
            ax.plot(xs, ys, marker="o", linewidth=1.8, label=method)
        ax.set(title=f"HTTP P95 versus concurrent clients — {dataset}",
               xlabel="Concurrent clients", ylabel="Client-observed HTTP P95 (ms)")
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output / f"{dataset}_http_p95.svg", bbox_inches="tight")
        plt.close(fig)
        count += 1
    return count


def plot_final(root: Path) -> int:
    path = root / "reports/final/final_results.json"
    if not path.exists():
        return 0
    report = json.loads(path.read_text(encoding="utf-8"))
    output = root / "reports/final/figures"
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for dataset in DATASETS:
        if dataset not in report.get("dataset_results", {}):
            continue
        row = report["dataset_results"][dataset]
        val = row["validation_ndcg_at_10"]
        test = row["metrics"]["ndcg"]
        fig, ax = plt.subplots(figsize=(5.7, 3.8))
        xs = np.array([0, 1])
        ax.bar(xs, [val, test["mean"]], width=.55)
        ax.errorbar([1], [test["mean"]],
                    yerr=[[max(0, test["mean"] - test["ci_low"])],
                          [max(0, test["ci_high"] - test["mean"])]],
                    fmt="none", capsize=4)
        ax.set(xticks=xs, xticklabels=["Validation", "Final test"],
               ylabel="Mean NDCG@10", title=f"Frozen model — {dataset}")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        fig.savefig(output / f"{dataset}_validation_vs_test.svg", bbox_inches="tight")
        plt.close(fig)
        count += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path("."))
    args = p.parse_args()
    root = args.project_root.resolve()
    n_serving = plot_serving(root)
    n_final = plot_final(root)
    print(f"Generated {n_serving} serving charts and {n_final} final-evaluation charts")
    if not n_final:
        print("Final-test charts are omitted because no authorized final results exist")


if __name__ == "__main__":
    main()
