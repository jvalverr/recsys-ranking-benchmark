"""Create reproducible Stage 07 plots directly from optimization CSV outputs.

They keep modeling outputs unchanged and publish only aggregate figures.
Usage: python -m scripts.plot_optimization [--project-root .]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

DATASETS = {
    "movielens-1m": "MovieLens 1M",
    "retailrocket": "RetailRocket",
    "amazon-video-games": "Amazon Video Games",
}

SOURCE_NAMES = {
    "popularity": "Popularity",
    "recent_popularity": "Recent popularity",
    "knn": "Item–Item kNN",
    "als": "Implicit ALS",
    "rrf_deep": "RRF: popularity + kNN",
    "rrf_als": "RRF: + ALS",
    "rrf_recent": "RRF: + recency",
    "rrf_recent_als": "RRF: + recency + ALS",
}

RANKER_NAMES = {
    "rrf": "RRF",
    "logistic": "Logistic Regression",
    "lightgbm_classifier": "LightGBM Classifier",
    "lambdamart": "LambdaMART",
}

ABLATION_NAMES = {
    "without_user_history": "User history",
    "without_item_history": "Item history",
    "without_retrieval_signals": "Retrieval signals",
    "without_feature_interactions": "Feature interactions",
}

# A consistent, colorblind-aware palette lets readers follow the same
# retrieval methods across datasets and figure types.
COLORS = {
    "popularity": "#2563eb",
    "recent_popularity": "#0d9488",
    "knn": "#64748b",
    "als": "#a855f7",
    "rrf_deep": "#ea580c",
    "rrf_als": "#be185d",
    "rrf_recent": "#84cc16",
    "rrf_recent_als": "#111827",
    "rrf": "#ea580c",
    "logistic": "#2563eb",
    "lightgbm_classifier": "#0d9488",
    "lambdamart": "#a855f7",
}


def load_csv(path: Path, required: set[str]) -> pd.DataFrame:
    """They reject incomplete or malformed results instead of fabricating points."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing experiment output: {path}")
    frame = pd.read_csv(path)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{path}: empty experiment summary")
    return frame


def style_axes(ax, *, ylabel: str, xlabel: str = "Candidate pool size") -> None:
    """They keep common axes legible inside GitHub's Markdown viewer."""
    ax.set_xlabel(xlabel, labelpad=10)
    ax.set_ylabel(ylabel, labelpad=10)
    ax.grid(axis="y", alpha=0.18, linewidth=0.8)
    ax.set_axisbelow(True)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)


def save_figure(fig, path: Path) -> None:
    """They export vector figures suited to Markdown and scalable displays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)


def pool_positions(frame: pd.DataFrame) -> tuple[list[int], list[int]]:
    sizes = sorted(set(frame["pool_size"].astype(int)))
    return sizes, list(range(len(sizes)))


def candidate_recall_plot(frame: pd.DataFrame, dataset: str, dest: Path) -> None:
    """They show retrieval recall for multiple candidate budgets and sources."""
    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    sizes, positions = pool_positions(frame)
    ordered = [
        "popularity", "recent_popularity", "knn", "als",
        "rrf_deep", "rrf_als", "rrf_recent_als",
    ]
    for method in ordered:
        subset = frame.loc[frame.method.eq(method)].set_index("pool_size")
        if subset.empty:
            continue
        if not set(sizes).issubset(subset.index):
            raise ValueError(f"Missing pool sizes for {dataset}/{method}")
        y = subset.loc[sizes, "candidate_recall_micro"].to_numpy(dtype=float)
        ax.plot(
            positions, y, marker="o", markersize=5.0, linewidth=2.05,
            color=COLORS[method], label=SOURCE_NAMES[method],
            linestyle="--" if method in {"als", "knn"} else "-",
        )
    ax.set_xticks(positions, [str(s) for s in sizes])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    style_axes(ax, ylabel="Candidate Recall (micro)")
    ax.set_title(f"{DATASETS[dataset]} · Candidate retrieval coverage", fontsize=16, pad=18)
    ax.legend(ncol=2, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.19), frameon=False)
    fig.text(.02, .015, "1,000 held-out positive-target users · same targets across methods · nested prefixes", fontsize=9, color="#475569")
    fig.subplots_adjust(bottom=.34, top=.86)
    save_figure(fig, dest)


def ranker_depth_plot(frame: pd.DataFrame, dataset: str, dest: Path) -> None:
    """They isolate the frozen-ranker response to progressively deeper candidate sets."""
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    sizes, positions = pool_positions(frame)
    for method in RANKER_NAMES:
        subset = frame.loc[frame.method.eq(method)].set_index("pool_size")
        if subset.empty:
            raise ValueError(f"Missing frozen-ranker method {method} for {dataset}")
        ys = subset.loc[sizes, "ndcg_at_10"].to_numpy(dtype=float)
        ax.plot(positions, ys, linewidth=2.3, marker="o", label=RANKER_NAMES[method], color=COLORS[method])
    ax.set_xticks(positions, [str(s) for s in sizes])
    ax.set_ylim(bottom=0)
    style_axes(ax, ylabel="Mean observed NDCG@10")
    ax.set_title(f"{DATASETS[dataset]} · Frozen rankers vs. pool depth", fontsize=16, pad=18)
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, -.19), frameon=False, fontsize=9)
    fig.text(.02, .015, "200-user subset · rankers trained on the original pool · out-of-distribution sensitivity", fontsize=9, color="#475569")
    fig.subplots_adjust(bottom=.31, top=.86)
    save_figure(fig, dest)


def ablation_plot(frame: pd.DataFrame, dataset: str, dest: Path, paired: pd.DataFrame | None = None) -> None:
    """They plot refitted, paired deltas; error bars appear only when actual CSV intervals exist."""
    fig, ax = plt.subplots(figsize=(10.6, 5.5))
    groups = list(ABLATION_NAMES)
    x = np.arange(len(groups), dtype=float)
    bar_width = 0.25
    models = ["logistic", "lightgbm_classifier", "lambdamart"]
    for j, method in enumerate(models):
        sub = frame.loc[frame.model.eq(method)].set_index("ablation")
        if not set(groups).issubset(sub.index):
            raise ValueError(f"Missing feature ablations for {dataset}/{method}")
        vals = sub.loc[groups, "delta_vs_refit_full"].to_numpy(dtype=float)
        yerr = None
        if paired is not None and {"ablation", "model", "ci_low", "ci_high"}.issubset(paired.columns):
            part = paired.loc[paired.model.eq(method)].set_index("ablation")
            if set(groups).issubset(part.index):
                low = part.loc[groups, "ci_low"].to_numpy(dtype=float)
                high = part.loc[groups, "ci_high"].to_numpy(dtype=float)
                yerr = np.vstack([np.maximum(0, vals - low), np.maximum(0, high - vals)])
        ax.bar(
            x + (j - 1) * bar_width, vals, width=bar_width,
            color=COLORS[method], label=RANKER_NAMES[method],
            yerr=yerr, capsize=2.5 if yerr is not None else 0,
            error_kw={"elinewidth": 1, "alpha": .75},
        )
    ax.axhline(0, color="#334155", linewidth=1.1)
    ax.set_xticks(x, [ABLATION_NAMES[a] for a in groups], rotation=12, ha="right")
    style_axes(ax, xlabel="Removed feature group (models retrained)", ylabel="Δ NDCG@10 vs. full-feature refit")
    ax.set_title(f"{DATASETS[dataset]} · Feature ablation", fontsize=16, pad=18)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -.41), frameon=False, fontsize=9)
    fig.text(.02, .015, "Exploratory deltas on the same 1,000 users · intervals, when available, are descriptive", fontsize=9, color="#475569")
    fig.subplots_adjust(bottom=.36, top=.87)
    save_figure(fig, dest)


def retrieval_cost_plot(frame: pd.DataFrame, dataset: str, dest: Path) -> None:
    """They relate observed ranking quality to full-depth retrieval creation cost."""
    latest = int(frame.pool_size.max())
    sub = frame.loc[frame.pool_size.eq(latest)].copy()
    sub = sub.loc[
        sub.method.isin(["popularity", "recent_popularity", "knn", "als", "rrf_deep", "rrf_als", "rrf_recent_als"])
    ]
    if sub.empty:
        raise ValueError(f"No quality-cost rows for {dataset}")
    fig, ax = plt.subplots(figsize=(10.6, 5.5))
    for row in sub.itertuples(index=False):
        ms = float(row.full_depth_generation_p95_ms)
        if not np.isfinite(ms) or ms <= 0:
            continue
        ax.scatter(ms, float(row.ndcg_at_10), s=70, color=COLORS[row.method], zorder=3)
        ax.annotate(
            SOURCE_NAMES[row.method], xy=(ms, float(row.ndcg_at_10)),
            xytext=(7, -15 if row.method == "rrf_recent_als" else 12 if row.method == "rrf_als" else 5),
            textcoords="offset points", fontsize=8.5,
            color=COLORS[row.method],
        )
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    style_axes(ax, xlabel="Full-depth generation P95 (ms, log axis)", ylabel="Observed NDCG@10")
    ax.set_title(f"{DATASETS[dataset]} · Retrieval quality–cost trade-off", fontsize=16, pad=18)
    fig.text(.02, .015, "P95 is measured at maximum source depth, NOT separately for each budget · excludes model scoring", fontsize=9, color="#475569")
    fig.subplots_adjust(bottom=.18, top=.86)
    save_figure(fig, dest)


def build_for_dataset(root: Path, dataset: str, figures: Path) -> list[Path]:
    base = root / "data" / "processed" / dataset / "optimization"
    retrieval = base / "retrieval_als" / "summary.csv"
    if not retrieval.is_file():
        retrieval = base / "retrieval" / "summary.csv"
    data = load_csv(retrieval, {
        "method", "pool_size", "candidate_recall_micro", "ndcg_at_10", "full_depth_generation_p95_ms"
    })
    rerank = load_csv(base / "reranking_sensitivity" / "summary.csv", {
        "method", "pool_size", "ndcg_at_10"
    })
    ablation = load_csv(base / "ablations" / "summary.csv", {
        "ablation", "model", "delta_vs_refit_full"
    })
    paired_path = base / "ablations" / "paired_deltas.csv"
    paired = pd.read_csv(paired_path) if paired_path.is_file() else None
    outputs = {
        "candidate_recall": lambda p: candidate_recall_plot(data, dataset, p),
        "ranking_depth": lambda p: ranker_depth_plot(rerank, dataset, p),
        "feature_ablation": lambda p: ablation_plot(ablation, dataset, p, paired),
        "retrieval_cost": lambda p: retrieval_cost_plot(data, dataset, p),
    }
    result = []
    for label, draw in outputs.items():
        file = figures / f"{dataset}_{label}.svg"
        draw(file)
        result.append(file)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--dataset", choices=list(DATASETS) + ["all"], default="all")
    args = parser.parse_args()
    root = args.project_root.resolve()
    figures = root / "reports" / "optimization" / "figures"
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for dataset in datasets:
        files = build_for_dataset(root, dataset, figures)
        for file in files:
            print(f"Generated: {file}")


if __name__ == "__main__":
    main()
