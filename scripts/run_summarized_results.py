"""Summarize validated ranking benchmarks across three datasets."""

import json
from pathlib import Path


DATASETS = (
    "movielens-1m",
    "retailrocket",
    "amazon-video-games",
)

MODELS = (
    "rrf",
    "logistic",
    "lightgbm_classifier",
    "lambdamart",
)


for dataset in DATASETS:

    path = (
        Path("data/processed")
        / dataset
        / "benchmark"
        / "validation"
        / "summary.json"
    )

    if not path.exists():
        print(f"Missing report: {dataset}")
        continue

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    coverage = report["coverage"]

    estimates = {
        row["method"]: row
        for row in report["model_metric_intervals"]
        if row["metric"] == "ndcg"
    }

    comparisons = {
        row["method"]: row
        for row in report["paired_comparisons_vs_rrf"]
    }

    latency = {
        row["method"]: row
        for row in report.get("latency", [])
    }

    print(f"\n## {dataset}")
    print(
        f"Users: {coverage['evaluated_users']:,}"
    )
    print(
        "Candidate Recall: "
        f"{coverage['candidate_recall_micro']:.2%}"
    )
    print(
        "Target catalog coverage: "
        f"{coverage['target_catalog_coverage']:.2%}"
    )

    print(
        "\n| Model | NDCG@10 | 95% CI | "
        "Delta vs RRF | Holm p | P95 (ms) |"
    )
    print(
        "|---|---:|---:|---:|---:|---:|"
    )

    for model in MODELS:

        metric = estimates[model]
        comparison = comparisons.get(model)
        timing = latency.get(model)

        ci = (
            f"[{metric['ci_low']:.4f}, "
            f"{metric['ci_high']:.4f}]"
        )

        delta = (
            f"{comparison['mean_difference']:+.4f}"
            if comparison
            else "—"
        )

        p_value = (
            f"{comparison['p_value_holm']:.4f}"
            if comparison
            else "—"
        )

        p95 = (
            f"{timing['p95_ms']:.3f}"
            if timing
            else "—"
        )

        print(
            f"| {model} | "
            f"{metric['mean']:.4f} | "
            f"{ci} | "
            f"{delta} | "
            f"{p_value} | "
            f"{p95} |"
        )
