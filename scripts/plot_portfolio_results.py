"""Generate an exact, reproducible overview of the released Stage 09 results.

This command reads ONLY the already-published aggregate final_results.json.
It does not load held-out targets or trigger model inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASETS = (
    ("movielens-1m", "MovieLens 1M"),
    ("retailrocket", "RetailRocket"),
    ("amazon-video-games", "Amazon Video Games"),
)


def build_figure(results: dict, output: Path) -> Path:
    """Plot within-dataset validation/test outcomes and frozen-catalog constraints."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if set(dict(DATASETS)) - set(results.get("dataset_results", {})):
        raise ValueError("Aggregate report is missing a dataset")
    if results.get("policy") != "frozen_original_train_cutoff_no_refit_no_validation_history":
        raise ValueError("Unexpected final-release evaluation policy")

    background = "#0B1421"
    panel = "#152336"
    light = "#EAF2FA"
    muted = "#ABBBCE"
    validation = "#70869E"
    test = "#43C9B5"
    accent = "#FFCA73"
    grid = "#334459"

    fig = plt.figure(figsize=(15.4, 7.65), dpi=130, facecolor=background)
    gs = fig.add_gridspec(2, 3, left=.065, right=.96, top=.80, bottom=.16,
                          wspace=.25, hspace=.42, height_ratios=[1.10, .96])
    fig.text(.065, .945, "RECOMMENDER SYSTEMS  /  FINAL EVIDENCE", color=accent,
             fontsize=11, weight="bold", family="DejaVu Sans")
    fig.text(.065, .889, "What held up out of time - and what did not", color=light,
             fontsize=20, weight="bold", family="DejaVu Sans")
    fig.text(.065, .841, "Frozen model selection  |  1,000 held-out positive-target users per dataset",
             color=muted, fontsize=10)
    fig.legend([Patch(color=validation), Patch(color=test)],
               ["Validation", "Held-out test"], loc="upper right",
               bbox_to_anchor=(.965, .84), ncol=2, frameon=False,
               labelcolor=light, fontsize=10)

    for col, (key, label) in enumerate(DATASETS):
        row = results["dataset_results"][key]
        valid = float(row["validation_ndcg_at_10"])
        held = float(row["metrics"]["ndcg"]["mean"])
        candidate = float(row["candidate_recall_micro"])
        catalog = float(row["target_catalog_coverage"])
        fallback = float(row["fallback_rate"])
        method = row["method"].upper() if row["method"] == "rrf" else "Logistic Regression"

        ax = fig.add_subplot(gs[0, col], facecolor=panel)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylim(0, 1.75 * max(valid, held, 1e-5))
        ax.set_xlim(-.7, 1.7)
        ax.bar([0, 1], [valid, held], width=.54,
               color=[validation, test], zorder=3)
        ax.set_xticks([0, 1], ["Validation", "Final test"])
        ax.tick_params(axis="x", colors=muted, length=0, labelsize=10, pad=9)
        ax.tick_params(axis="y", left=False, labelleft=False)
        for i, value in enumerate([valid, held]):
            ax.text(i, value + max(valid, held) * .05, f"{value:.4f}",
                    color=light, fontsize=13, ha="center", weight="bold")
        delta = (held / valid - 1) * 100
        ax.text(.02, .985, f"{label}", transform=ax.transAxes,
                fontsize=12.5, color=light, weight="bold", va="top")
        ax.text(.02, .890, method + f"  |  {delta:+.1f}% vs validation",
                transform=ax.transAxes, fontsize=9.5, color=muted, va="top")

        ax2 = fig.add_subplot(gs[1, col], facecolor=panel)
        for sp in ax2.spines.values():
            sp.set_visible(False)
        ax2.set_xlim(0, 1.18)
        ax2.set_ylim(-.9, 2.8)
        metrics = [
            ("Eligible targets", catalog, "#77A3DF"),
            ("Candidate recall", candidate, "#43C9B5"),
            ("Fallback requests", fallback, "#FFCA73"),
        ]
        for i, (name, value, color) in enumerate(metrics):
            y = 2 - i
            ax2.barh(y, 1, color=grid, height=.37, left=0, zorder=1)
            ax2.barh(y, value, color=color, height=.37, left=0, zorder=2)
            ax2.text(0, y + .32, name, color=muted, fontsize=10, ha="left", va="bottom")
            ax2.text(1.015, y, f"{value:.1%}", color=light,
                     fontsize=10, ha="left", va="center", weight="bold")
        ax2.tick_params(left=False, bottom=False, labelbottom=False, labelleft=False)

    fig.text(.065, .098,
             "Each NDCG panel has its own vertical scale. Metrics are not directly comparable across datasets.",
             color=muted, fontsize=9)
    fig.text(.065, .061,
             "Read-once held-out release; frozen training-cutoff catalog. Source: reports/final/final_results.json",
             color=muted, fontsize=9)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format=output.suffix.lstrip(".") or "svg",
                facecolor=background, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("reports/final/final_results.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/assets/results-overview.svg"))
    args = parser.parse_args()
    payload = json.loads(args.data.read_text(encoding="utf-8"))
    print(f"Stage 10 results figure: {build_figure(payload, args.output)}")


if __name__ == "__main__":
    main()
