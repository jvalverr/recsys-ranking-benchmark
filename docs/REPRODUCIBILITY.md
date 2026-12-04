# Reproducibility: From Public Data to Model Serving

This guide explains how to reconstruct the experimental pipeline and the local inference service. It separates computations that require **public original datasets** from checks that run on a **clean clone with synthetic fixtures**, and explicitly preserves the **one-time final-test boundary**.

[Project overview](../README.md) · [Problem framing](PROBLEM_FRAMING.md) · [Experimental design](EXPERIMENTS.md) · [Deployment](DEPLOYMENT.md) · [CI](CI_AND_TESTING.md)

## Reproducibility levels

| Task | Original datasets needed? | Fitted serving bundles needed? | Can run in public CI? |
|:--|:--:|:--:|:--:|
| Synthetic-fixture test suite | No | No | Yes |
| Rebuild the published scientific SVG | No; uses released aggregate JSON | No | Yes |
| Replay the sanitized demonstration | No | No | Yes |
| Docker **image build** | No | No | Yes |
| Rebuild preprocessing, retrieval and trained rankers | **Yes** | Produced during workflow | No |
| Start Docker API with all three real models | No, if bundles are already built | **Yes** | No |
| Verify inference parity and record a fresh demo | No, if bundles are already built | **Yes** | No |
| Repeat the original held-out test release | **Not permitted under the frozen protocol** | N/A | No |

A fresh clone does not include original files under `data/`, historical snapshots, or serialized estimators. They are intentionally excluded from public version control.

## Environment setup

**Reference environments:** the original fitted-model development ran on macOS / Python **3.13.2** with NumPy **1.26.4**, SciPy **1.14.1**, scikit-learn **1.5.2** and LightGBM **4.6.0**. The containerized service uses **Python 3.12** and pinned serving dependencies. GitHub Actions uses Python 3.12 and a compatible PyArrow pin.

For a normal local working environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest tests/ -q
```

On macOS, LightGBM may require `brew install libomp`. For the **exact GitHub Actions dependency set**, including the PyArrow 25.0.1 compatibility constraint, see [CI and testing](CI_AND_TESTING.md). The visual dependency Pillow is in the **consolidated `requirements.txt`**; there is no separate portfolio requirements file.

If reproducing historical trained-model predictions, preserve the documented package versions and saved bundle fingerprints. Matching code alone is insufficient to guarantee identical fitted models.

## Obtain and prepare source data

Download the original public datasets from their publishers:

- [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) — explicit 1–5 ratings; ≥4 positive.
- [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) — views, carts and transactions; event-positive default task.
- [Amazon Reviews 2023 — Video Games](https://amazon-reviews-2023.github.io/main.html) — explicit ratings; ≥4 positive.

Place the downloaded original files in the dataset-specific locations expected by the adapters under `data/raw/` (see the adapter configuration and validation report). **Do not publish or redistribute the original datasets through the repository.**

From the repository root:

```bash
for dataset in movielens-1m retailrocket amazon-video-games; do
  python -m scripts.prepare_data --dataset "$dataset"
  python -m scripts.prepare_modeling --dataset "$dataset"
done
```

This validates records and timestamps, creates standardized Parquet tables, constructs the global chronological partitions and records historical support diagnostics. The pipeline uses distinct training/validation/test windows. See [experimental design](EXPERIMENTS.md) for relevance policies, inner splits, user sampling and leakage controls.

## Fit and validate retrieval and ranking

```bash
for dataset in movielens-1m retailrocket amazon-video-games; do
  python -m scripts.run_retrieval fit --dataset "$dataset"
  python -m scripts.run_ranking fit --dataset "$dataset"
  python -m scripts.run_ranking evaluate --dataset "$dataset"
  python -m scripts.benchmark --dataset "$dataset"
done
```

The commands fit Popularity + sparse Item–Item kNN, build 19 historical features, train Logistic Regression/LightGBM/LambdaMART and evaluate the original candidates on **validation**. Published experiment selections and original validation artifacts are preserved in [Baseline v1](../reports/baselines/v1/README.md).

Optional retrieval-sensitivity and ablation analyses are orchestrated with:

```bash
python -m scripts.run_optimization \
  --dataset movielens-1m --experiment all
python -m scripts.plot_optimization
```

Repeat for the other datasets if desired. Implicit ALS requires the optional `implicit` dependency and compatible optimization configuration. These are **new exploratory validation calculations**, not permission to reselect the already released final-test model.

## Build the serving bundles

```bash
for dataset in movielens-1m retailrocket amazon-video-games; do
  python -m scripts.build_serving_bundle --dataset "$dataset"
done
```

Each builder output is placed at `artifacts/serving/<dataset>/`. It includes verified indexes/models and a snapshot of interactions **before the training cutoff**, not validation or test outcomes. The bundle builder validates provenance and rejects unexpected overwrites; do not force overwrite without preserving the original frozen artifacts.

The Docker image is built independently of these bundles, and Compose mounts `artifacts/serving/` read-only. See [deployment instructions](DEPLOYMENT.md) for local startup and health checks.

## Verify real inference in Docker

```bash
docker compose build
docker compose up -d
docker compose ps
curl -sS http://127.0.0.1:8000/health

python -m scripts.verify_docker
python -m scripts.verify_docker_parity
python -m scripts.verify_serving_robustness
```

The numerical parity test compares the same inputs through the local model registry and the Docker HTTP interface. The functional test validates fallback, supervised ranking and HTTP behavior on real fitted artifacts. A passing Docker **image-build** job in CI alone is not a substitute.

Reproduce the independently collected localhost throughput and tail-latency experiment:

```bash
python -m scripts.benchmark_serving \
  --requests-per-dataset 200 \
  --concurrency 1,4,8 \
  --cold-fraction 0.25
python -m scripts.plot_final_evaluation
```

See [serving evidence](../reports/serving/README.md) and [load-test details](../reports/serving/load_test.md). Repeat runs for variability estimates only if desired; such operational checks **never read the final-test labels**.

## Recreate portfolio visuals without private data

```bash
python -m scripts.plot_portfolio_results \
  --data reports/final/final_results.json \
  --output docs/assets/results-overview.svg

python -m scripts.portfolio_demo \
  --from-json docs/examples/observed-movielens-logistic-coldstart.json \
  --gif docs/assets/serving-flow.gif \
  --json demo/output/response.json
```

The figure uses released **aggregate** results. The GIF is labeled as a **recorded response replay**, not a live HTTP capture; producing a new capture from the real Docker API is covered by [demo instructions](PORTFOLIO_DEMO.md).

## Preserve the final evaluation

The selected methods were locked under Git tag `final-selection-v1`, and the one-time authorized held-out evaluation has **already completed**. Its results are recorded in [the final evaluation report](../reports/final/README.md) and [scientific interpretation](../reports/final/INTERPRETATION.md); the receipt is `reports/final/test_attempt.json`.

**Do not execute `python -m scripts.final_evaluation release` again, delete `test_attempt.json`, or adjust the frozen model selection based on the final results.** The report and plots should be reproduced from **already saved aggregate JSON**; a new research iteration would need a new and genuinely untouched evaluation cohort.

Note: `python -m scripts.final_evaluation render` may **overwrite editorial prose** in `reports/final/README.md`. For the portfolio overview, prefer the dedicated aggregate plot command above; preserve the released scientific documentation in version control.

[Back to the project overview](../README.md)
