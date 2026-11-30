"""Print compact aggregate results without opening individual-user records."""

from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd

DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.project_root.resolve()
    for dataset in DATASETS:
        folder = root / "data" / "processed" / dataset / "optimization"
        print(f"\n## {dataset}")
        for label, file in (
            ("Candidate sensitivity", folder / "retrieval" / "summary.csv"),
            ("ALS candidate sensitivity", folder / "retrieval_als" / "summary.csv"),
            ("Frozen rankers at larger pools", folder / "reranking_sensitivity" / "summary.csv"),
            ("Retrained feature ablations", folder / "ablations" / "summary.csv"),
            ("LambdaMART hyperparameters", folder / "ablations" / "lambda_hyperparameter_sensitivity.csv"),
        ):
            if file.is_file():
                print(f"\n### {label}\n")
                print(pd.read_csv(file).round(5).to_string(index=False))
            else:
                print(f"\n{label}: not executed")


if __name__ == "__main__":
    main()
