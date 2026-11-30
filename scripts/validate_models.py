"""Inspect ranking quality across frozen candidate sets."""

import json
import pandas as pd

from pathlib import Path


dataset = "movielens-1m"

directory = (
    Path("data/processed")
    / dataset
    / "ranking"
    / "validation"
)

report = json.loads(
    (directory / "summary.json").read_text(
        encoding="utf-8"
    )
)

metrics = report["ranking_metrics_macro"]

rows = []

# They compare the retrieval baseline and learned models
# under the same evaluation queries and candidate sets.
for model in (
    "rrf",
    "logistic",
    "lightgbm_classifier",
    "lambdamart",
):

    rows.append({
        "model": model,
        "ndcg_at_10": metrics[
            f"{model}_ndcg_at_k"
        ],
        "recall_at_10": metrics[
            f"{model}_recall_at_k"
        ],
        "map_at_10": metrics[
            f"{model}_map_at_k"
        ],
    })

results = pd.DataFrame(rows)

print(
    results.sort_values(
        "ndcg_at_10",
        ascending=False,
    ).to_string(
        index=False
    )
)

print(
    "\nCandidate Recall:",
    report["candidate_recall_micro"],
)

print(
    "Evaluation users:",
    report["selected_users"],
)
