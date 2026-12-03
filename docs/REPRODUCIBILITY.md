# Reproducibility and environment setup

This guide collects full commands that were previously repeated throughout the root README. Scripts reference the repository root unless stated otherwise. **The real input datasets and trained bundles are not distributed in Git.** A clone can run synthetic unit tests, rebuild published plots and build the Docker image, but cannot start inference with three real model bundles until data preparation and model fitting are completed.

## Environments

- **GitHub Actions (fixture-based tests):** Python 3.12 on Ubuntu; installs `requirements.txt`, `requirements-serving-lock.txt` and `requirements-portfolio.txt`.
- **Verified local execution:** Python 3.13.2 on macOS, with the frozen training-model libraries (`numpy 1.26.4`, `scipy 1.14.1`, `scikit-learn 1.5.2`, `lightgbm 4.6.0`).
- **Docker serving:** `python:3.12-slim`; pinned runtime plus DuckDB required indirectly by the existing feature module.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-serving-lock.txt
python -m pip install -r requirements-portfolio.txt
python -m pip install -e . --no-deps
python -m pip check
python -m pytest tests/ -q
```

For an existing macOS environment with Python 3.13.2, preserve the tested scientific dependencies and use its existing virtual environment. On macOS, LightGBM may require `brew install libomp`. On Windows, use `.venv\Scripts\activate`.

**Do not blindly upgrade the NumPy/scikit-learn/LightGBM versions used to persist the fitted models.** NumPy 1.26.4 has no official Linux wheel for Python 3.13, which is why the Docker runtime uses Python 3.12. The local-versus-Docker numerical parity test is a specific empirical compatibility check.

## Prepare the three datasets

Download the public datasets from [MovieLens](https://grouplens.org/datasets/movielens/1m/), [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) and [Amazon Reviews 2023 — Video Games](https://amazon-reviews-2023.github.io/main.html). Organize source files under the dataset-specific paths in `data/raw/` according to the adapters, then run:

```bash
python -m scripts.prepare_data --dataset movielens-1m
python -m scripts.prepare_data --dataset retailrocket
python -m scripts.prepare_data --dataset amazon-video-games

python -m scripts.prepare_modeling --dataset movielens-1m
python -m scripts.prepare_modeling --dataset retailrocket
python -m scripts.prepare_modeling --dataset amazon-video-games
```

Exploratory notebooks live under `notebooks/`, with a consolidated [EDA report](../reports/eda/README.md). Launch `python -m jupyter lab` if JupyterLab is installed.

## Fit the Stage 04–05 baselines

```bash
for dataset in movielens-1m retailrocket amazon-video-games; do
  python -m scripts.run_retrieval fit --dataset "$dataset"
  python -m scripts.run_ranking fit --dataset "$dataset"
  python -m scripts.run_ranking evaluate --dataset "$dataset"
  python -m scripts.benchmark --dataset "$dataset"
done
```

The retrieval validation workflow can be run independently:

```bash
python -m scripts.run_retrieval evaluate \
  --dataset movielens-1m --split validation --max-users 1000
```

For the exploratory Stage 07 experiments, install `requirements-optional-stage07.txt` if using ALS, and use:

```bash
python -m scripts.run_optimization --dataset movielens-1m --experiment all
python -m scripts.plot_optimization
```

These are **new computations** from source datasets and configurations; numerical reproduction depends on matching original versions, files, cutoffs and seeds. Their aggregate results and fingerprints are preserved under `reports/benchmark/`, `reports/optimization/` and `reports/baselines/v1/`.

## Build all real serving bundles

```bash
for dataset in movielens-1m retailrocket amazon-video-games; do
  python -m scripts.build_serving_bundle --dataset "$dataset"
done
```

The bundle builder rejects stale inputs and does not package validation/test labels. Bundles contain immutable retrieval and ranking artifacts with a pre-cutoff historical SQLite snapshot. They are stored under **gitignored** `artifacts/serving/` and mounted read-only in Docker. Do **not** commit those snapshots: they contain individual user histories.

## Start and verify the API

```bash
docker compose build
docker compose up -d
docker compose ps
curl -sS http://127.0.0.1:8000/health

python -m scripts.verify_docker
python -m scripts.verify_docker_parity
python -m scripts.verify_serving_robustness
```

The API is localhost-only (`127.0.0.1:8000`). Browse `http://127.0.0.1:8000/docs` for interactive Swagger UI; it is not embedded in the root README. The service supports optional `RECSYS_API_KEY`; store credentials outside Git and pass `X-API-Key` on secured requests.

## Independent operational benchmarking

```bash
python -m scripts.benchmark_serving \
  --requests-per-dataset 200 --concurrency 1,4,8 --cold-fraction 0.25
python -m scripts.plot_final_evaluation
```

These requests use pre-cutoff historical snapshots and unknown synthetic user IDs. The benchmark is independent from reserved test-target labels. Reported P95 values include localhost HTTP round-trip rather than only reranking time. Preserve per-run context and avoid interpreting these values as production SLOs.

## Rebuild portfolio visuals from already-released aggregates

```bash
python -m scripts.plot_portfolio_results \
  --data reports/final/final_results.json \
  --output docs/assets/results-overview.svg

python -m scripts.portfolio_demo \
  --from-json docs/examples/observed-movielens-logistic-coldstart.json \
  --gif docs/assets/serving-flow.gif
```

The GIF replay uses a previously observed, sanitized local HTTP response, **not a current live call**. To produce new authentic evidence from the actual service, see [the demo guide](PORTFOLIO_DEMO.md).

## Final test: preserved, not repeated

Stage 09 was released once with frozen model selection under Git tag `final-selection-v1`. Its results are stored in `reports/final/final_results.json` and interpreted in [`reports/final/INTERPRETATION.md`](../reports/final/INTERPRETATION.md). The final-test receipt `reports/final/test_attempt.json` must remain preserved. **Do not rerun `release` or delete the receipt.** Report regeneration uses **only** saved aggregate metrics:

```bash
python -m scripts.final_evaluation render
python -m scripts.plot_final_evaluation
```

A newly cloned repository does not get permission to redo the historical read-once final test simply because it does not contain private local files. Any additional model iteration requires a new validation design and untouched subsequent evaluation data.
