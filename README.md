
<div align="center">

<sub>APPLIED DATA SCIENCE · RECOMMENDER SYSTEMS · EXPERIMENTAL MACHINE LEARNING</sub>

<h1>Recommender Systems:<br>From Retrieval to Learning-to-Rank</h1>

<p><strong>A reproducible two-stage recommendation benchmark with temporal evaluation, supervised ranking, and statistical analysis.</strong></p>

<p>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Three datasets" src="https://img.shields.io/badge/Datasets-3-505C6E?style=flat-square">
  <img alt="Four ranking methods" src="https://img.shields.io/badge/Ranking%20Methods-4-505C6E?style=flat-square">
  <img alt="Statistical evaluation" src="https://img.shields.io/badge/Evaluation-Statistical-238636?style=flat-square">
</p>

<p><em>From raw interactions to statistically evaluated recommendation rankings.</em></p>

[Overview](#overview) ·
[Datasets](#datasets) ·
[Study design](#study-design) ·
[Experimental results](#experimental-results) ·
[Reproducibility](#reproducibility) ·
[References](#references)

</div>

---

## Overview

Recommendation systems must balance relevance, coverage, and computational efficiency. A sophisticated ranking model offers limited value when candidate retrieval fails to identify relevant items or when improvements do not justify additional complexity.

This project examines a central question:

> **When does supervised learning-to-rank improve recommendations over simpler retrieval-based strategies, and what is the computational cost of that improvement?**

The benchmark implements an end-to-end experimental workflow covering data ingestion, exploratory analysis, temporal preprocessing, sparse candidate retrieval, feature engineering, supervised ranking, and statistical evaluation.

Its principal contributions are:

- **A reproducible two-stage recommendation architecture**, combining non-personalized and collaborative retrieval with supervised reranking.
- **Chronological evaluation with leakage controls**, including separate training histories, validation windows, and cold-start diagnostics.
- **A controlled comparison of ranking objectives**, from Reciprocal Rank Fusion (RRF) to Logistic Regression, LightGBM Classifier, and LambdaMART.
- **A comprehensive evaluation protocol**, reporting ranking quality, candidate recall, catalog coverage, statistical uncertainty, and computational costs.


The experiments combine statistically evaluated ranking baselines with retrieval-depth sensitivity, collaborative filtering, implicit matrix factorization, cold-start analysis, and feature ablations.

The results show how candidate availability, historical interaction patterns, and computational constraints influence recommendation effectiveness. They also demonstrate why increased model complexity and larger candidate pools do not necessarily lead to better Top-10 rankings.

The project provides reproducible evidence for comparing retrieval and ranking strategies across heterogeneous recommendation environments, supported by controlled validation experiments, statistical analysis, and computational-cost measurements.


---

## Datasets

The benchmark uses three public datasets representing distinct recommendation environments. Each dataset is processed independently, preserving its original feedback semantics and temporal characteristics.

| Dataset | Interactions | Users | Items | Feedback, relevance, and characteristics |
|:---|---:|---:|---:|:---|
| **[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)** | ~1,000,209 | 6,040 | 3,706 | **Explicit feedback:** 1–5 ratings; ratings ≥ 4 define positive relevance. The dataset supports collaborative filtering and preference-based ranking. Unrated movies are not confirmed negative preferences. [EDA notebook](notebooks/01_movielens_eda.ipynb) |
| **[RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)** | 2,756,101 | 1,407,580 | 235,061 | **Implicit feedback:** 2,664,312 views, 69,332 cart additions, and 22,457 transactions. The default task treats observed events as positives, preserving repeated interactions. Sparse user histories and new-user exposure are central challenges. [EDA notebook](notebooks/02_retailrocket_eda.ipynb) |
| **[Amazon Reviews 2023 — Video Games](https://amazon-reviews-2023.github.io/main.html)** | 814,586 | 94,762 | 25,612 | **Explicit feedback:** 1–5 ratings; ratings ≥ 4 define positive relevance. The dataset exhibits concentrated high ratings, long-term temporal variation, and substantial new-item exposure. Product metadata are available through `parent_asin` but are not used as predictive features in this benchmark. The exact 5-core filtering provenance has not been independently verified. [EDA notebook](notebooks/03_amazon_eda.ipynb) |

MovieLens figures describe the published dataset. RetailRocket and Amazon statistics come from the completed local ingestion and validation reports.

The preparation pipeline preserves repeated interactions and original source attributes, converts timestamps to UTC, and exports standardized event tables to Parquet. Original data remain unchanged and are not redistributed through this repository.

The exploratory analyses examine feedback distributions, activity concentration, temporal dynamics, and user/item availability. These findings inform the preprocessing and recommendation policies applied throughout the benchmark.

**[Explore the complete EDA report](reports/eda/README.md)**

---

## Study design

The benchmark follows a modular, two-stage recommendation architecture.

```mermaid
flowchart LR
    A["Load & EDA"] --> B["Time split"]
    B --> C["Retrieve"]
    C --> D["Re-rank"]
    D --> E["Evaluate"]
```

Each component has a distinct responsibility: preparing trustworthy historical information, retrieving potentially relevant items, refining candidate rankings, and measuring effectiveness under a controlled evaluation protocol.

### Chronological evaluation

The pipeline uses global timestamp boundaries to construct training, validation, and test partitions. Its default configuration requests a 70% / 15% / 15% split, with effective proportions adjusted to keep identical timestamps within the same partition.

Historical features and retrieval models use information available before their respective prediction boundaries.

For supervised ranking, an additional chronological split is created within the original training period. The earlier portion fits retrieval models and constructs historical features; the later portion supplies labeled candidate groups.

This design separates ranker training from external validation and prevents held-out outcomes from entering candidate generation.

The pipeline also distinguishes users and items known to the fitted model from those present in the historical event stream.

### Two-stage recommendation

**Stage 1 — Candidate retrieval**

Popularity provides a non-personalized baseline and fallback mechanism. Sparse Item–Item kNN generates collaborative candidates using cosine similarity, co-occurrence support, and shrinkage.

Reciprocal Rank Fusion combines the two retrieval lists without assuming comparable raw score scales.

Candidate generation preserves unique items, retrieval scores, source rankings, and method provenance.

**Stage 2 — Supervised reranking**

The ranking stage constructs **19 historical features** describing user activity, item popularity, collaborative signals, temporal recency, retrieval provenance, and feature interactions.

It compares three supervised approaches:

| Model | Learning objective | Role |
|:---|:---|:---|
| **Logistic Regression** | Linear pointwise classification | Interpretable supervised baseline |
| **LightGBM Classifier** | Nonlinear pointwise classification | Gradient-boosted candidate scoring |
| **LightGBM LambdaMART** | Groupwise learning-to-rank | Ranking-specific optimization |

All three models receive the same retrieved candidates and feature representation.

User and item identifiers, future relevance labels, and label-source indicators are excluded from the predictive feature matrix.

Missing future interactions may serve as proxy negatives during supervised training, but they are not treated as confirmed negative preferences.

---


## Experimental results

The benchmark evaluates two complementary aspects of recommendation quality: the effectiveness of supervised ranking over a fixed candidate pool and the ability of different retrieval strategies to recover relevant items.

Experiments are conducted independently on MovieLens 1M, RetailRocket, and Amazon Video Games, using chronological validation data and reproducible evaluation protocols.

### Ranking benchmark — Baseline v1

The initial benchmark compares Reciprocal Rank Fusion (RRF), Logistic Regression, LightGBM Classifier, and LambdaMART on identical candidate sets within each dataset.

The primary evaluation metric is **NDCG@10**, calculated over 1,000 validation users per dataset.

| Dataset | RRF | Logistic | LightGBM | LambdaMART | Candidate Recall |
|:---|---:|---:|---:|---:|---:|
| **MovieLens 1M** | **0.2982** | 0.2956 | 0.2934 | 0.2859 | 26.22% |
| **RetailRocket** | 0.0045 | 0.0033 | **0.0047** | 0.0035 | 3.19% |
| **Amazon Video Games** | 0.0106 | **0.0137** | 0.0121 | 0.0123 | 8.52% |

*Values represent mean NDCG@10. Bold indicates the highest observed value within each dataset.*

The statistical analysis uses paired user-bootstrap confidence intervals and Holm-adjusted comparisons against RRF.

Two results are supported under the applied statistical protocol:

- **MovieLens 1M:** LambdaMART performs below RRF (ΔNDCG@10 = −0.0124; adjusted p = 0.0006).
- **Amazon Video Games:** Logistic Regression improves NDCG@10 by approximately **29.8% relative to RRF** (adjusted p = 0.0054).

On RetailRocket, the differences between supervised methods and RRF are statistically inconclusive.

The benchmark establishes that more complex ranking models do not consistently outperform simpler retrieval-based methods.

The original results, configurations, and artifact fingerprints are preserved as **[Baseline v1](reports/baselines/v1/README.md)**.

**[Explore the statistical benchmark](reports/benchmark/README.md)**

### Retrieval optimization — Candidate coverage and diversity

The retrieval optimization study investigates candidate budgets of 100, 200, 500, and 1,000 items, alternative retrieval sources, recency-weighted popularity, and implicit Alternating Least Squares (ALS).

The experiments evaluate candidate recovery, initial ranking quality, cold-start behavior, and computational cost using the same 1,000-user validation cohorts.

| Dataset | Baseline v1 Recall | Deep RRF @1,000 | Best Recall @1,000 | Best retrieval configuration |
|:---|---:|---:|---:|:---|
| **MovieLens 1M** | 26.22% | 83.30% | **83.54%** | RRF + Recency + ALS |
| **RetailRocket** | 3.19% | 12.00% | **12.52%** | RRF + ALS |
| **Amazon Video Games** | 8.52% | 21.55% | **25.55%** | RRF + Recency + ALS |

*Candidate Recall is the proportion of observed-positive targets included in the retrieved candidate sets.*

The comparison with Baseline v1 reflects changes in candidate-pool size, source retrieval depth, and fusion strategy. It is not interpreted as the isolated causal effect of increasing pool size.

The deeper retrieval configurations substantially increase the proportion of relevant items available for subsequent ranking. However, **higher Candidate Recall does not necessarily produce higher NDCG@10**.

Within each retrieval method, larger candidate pools preserve the original Top-10 ordering. Therefore, increasing candidate depth alone leaves the method's NDCG@10 unchanged, even when the potential for better reranking increases.

![Candidate retrieval sensitivity — Amazon Video Games](reports/optimization/figures/amazon-video-games_candidate_recall.svg)

*Candidate Recall across retrieval methods and candidate budgets. The full report includes equivalent plots for MovieLens and RetailRocket.*

### What the optimization experiments reveal

**1. MovieLens — Popularity is an exceptionally strong retrieval baseline.**

At 1,000 candidates, popularity alone recovers **83.21%** of observed-positive targets, compared with **83.54%** for the best ALS-enhanced fusion.

The additional recovery is approximately **0.33 percentage points**.

Although ALS introduces new collaborative signals, the incremental coverage gain over popularity is small in this dataset.

**2. RetailRocket — Cold start dominates collaborative retrieval.**

Candidate Recall increases from 3.19% in Baseline v1 to 12.52% under the best expanded retrieval configuration.

However, the original evaluation identifies 929 users without retained training history among the 1,000 sampled users.

Standalone ALS provides candidates to only 5.2% of users in the optimization experiment.

These results demonstrate why collaborative retrieval must be complemented by non-personalized fallback strategies in sparse interaction environments.

**3. Amazon Video Games — Recency provides a competitive quality–cost trade-off.**

Recent Popularity achieves **25.38% Candidate Recall** at 1,000 candidates, close to the 25.55% obtained by the more expensive RRF + Recency + ALS configuration.

Nevertheless, the ALS-enhanced fusion improves initial Top-10 ranking quality. Recent Popularity reaches NDCG@10 of 0.0099, compared with 0.0132 for RRF + Recency + ALS.

The choice therefore involves a trade-off between candidate coverage, ranking effectiveness, and retrieval cost.

### Ranking sensitivity and feature ablations

The optimization study also examines whether the previously trained rankers benefit from deeper candidate pools.

These experiments use **200 users per dataset**, with the original ranking models kept frozen.

On MovieLens, RRF remains ahead of the supervised models, achieving NDCG@10 of approximately 0.3276 in the 200-user cohort.

On RetailRocket, LightGBM and LambdaMART deteriorate when evaluated on substantially larger candidate pools. Both reach NDCG@10 of zero at depths of 500 and 1,000 in this cohort.

On Amazon, LightGBM achieves approximately 0.0212 NDCG@10 at depth 1,000, compared with 0.0132 for RRF.

These findings illustrate that expanding the candidate pool changes the distribution of examples presented to the rankers. A model trained on smaller pools may not generalize effectively to deeper retrieval configurations.

The feature-ablation experiments independently retrain all three supervised models after removing groups of historical, retrieval, or interaction features.

The analyses reveal model-specific dependencies:

- **MovieLens:** LightGBM loses 0.0155 NDCG@10 when retrieval-signal features are removed.
- **RetailRocket:** Only 106 informative ranking groups are available during training, limiting the evidence available for supervised learning.
- **Amazon:** Removing retrieval signals reduces Logistic Regression by approximately 0.0020 NDCG@10, while removing feature interactions improves its observed score by approximately 0.0017.

The ablation differences are exploratory. They identify promising directions for model simplification and feature engineering, but do not establish statistically confirmed feature importance.

### Computational trade-offs

Retrieval diversification increases computational costs, particularly when ALS is included.

| Dataset | Deep RRF P95 | Best-recall fusion P95 | Relative cost |
|:---|---:|---:|---:|
| MovieLens 1M | 0.86 ms | 3.10 ms | ~3.6× |
| RetailRocket | 0.63 ms | 20.98 ms | ~33.3× |
| Amazon Video Games | 0.69 ms | 11.24 ms | ~16.3× |

These timings measure full-depth, per-user retrieval generation. They exclude downstream feature construction, supervised reranking, network communication, and complete service latency.

The additional retrieval cost is not always accompanied by a proportionate increase in relevant-candidate coverage.

For example, recent popularity on Amazon achieves nearly the same Candidate Recall as the highest-coverage ALS fusion at a substantially lower retrieval cost, although its initial NDCG@10 is also lower.

### Experimental conclusions

The combined experiments support four findings:

1. **Candidate retrieval is a primary constraint on recommendation quality.** Recovering relevant items is necessary before a ranker can place them in useful positions.
2. **Deeper candidate pools improve recovery but not necessarily Top-10 quality.** Ranking models must effectively exploit the additional candidates.
3. **Model complexity should be justified empirically.** Simple methods remain competitive, while ALS and learning-to-rank introduce costs that vary substantially across datasets.
4. **Cold-start behavior and historical availability determine which algorithms are applicable.** Collaborative methods cannot substitute for adequate fallback strategies.

The experiments demonstrate the importance of evaluating retrieval and ranking as separate, interconnected components rather than optimizing either stage in isolation.

### Detailed experimental reports

| Study | Documentation |
|:---|:---|
| **Baseline v1** | [Frozen benchmark and configurations](reports/baselines/v1/README.md) |
| **Statistical evaluation** | [Stage 06 — Ranking benchmark](reports/benchmark/README.md) |
| **Retrieval optimization and ablations** | [Stage 07 — Complete analysis and visualizations](reports/optimization/README.md) |

The optimization report contains the full set of 12 figures, candidate-depth analyses, ALS comparisons, cold-start diagnostics, feature-ablation results, and computational-cost measurements.

**Evaluation scope:** All reported findings use chronological validation data. Baseline statistical comparisons follow their declared paired evaluation protocol; optimization and ablation comparisons are exploratory. Results are interpreted within each dataset, and no causal online impact or final-test performance is claimed.



---


## Production-oriented inference

The project includes a working FastAPI service that computes **on-demand Top-K recommendations** from frozen training-time user histories, the fitted Popularity + Item-Item kNN retrieval index, RRF candidate fusion, and three supervised rankers. The service uses the same 19-feature schema established in the ranking experiments and does not access held-out validation or test targets.

The complete automated test suite passed on macOS with Python 3.13.2 (**62 passed; 10 dependency deprecation warnings**), including HTTP endpoint tests and an integration check of feature parity with the Stage 05 pipeline. Serving bundles were successfully generated and checksum-verified for all three datasets:

- **MovieLens 1M:** 4,870 historical users and 700,144 indexed user-item pairs.
- **RetailRocket:** 978,921 historical users and 1,496,559 indexed user-item pairs.
- **Amazon Video Games:** 79,333 historical users and 570,210 indexed user-item pairs.

The API starts successfully with all three bundles loaded. Swagger UI exposes `GET /health`, `GET /models`, `POST /recommend`, and `GET /metrics`. Real MovieLens requests returned Top-K recommendations using RRF and Logistic Regression, including a verified popularity fallback for an identifier absent from the frozen snapshot.

![FastAPI Swagger UI](reports/serving/figures/swagger-ui.png)

To reproduce the local demo:

```bash
python -m scripts.build_serving_bundle --dataset movielens-1m
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to explore the API. The service performs real inference from saved models rather than returning precomputed validation predictions. Its historical snapshots are intentionally frozen; live data updates, container deployment verification, and production-scale load testing are outside the demonstrated runtime scope.

**[API architecture, verified execution, bundle statistics, and reproducibility](reports/serving/README.md)**



---

## Reproducibility

The project separates reusable computational logic from experiment execution and reporting.

Core implementations reside in `src/recsys/`, dataset and experiment configurations in `configs/`, executable workflows in `scripts/`, exploratory notebooks in `notebooks/`, and consolidated results in `reports/`.

Original and generated datasets are stored locally under `data/` and excluded from Git version control.

### 1. Environment setup

The project uses Python 3.11+ and has been executed on macOS with Python 3.13.2.

Users create an isolated environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

On Windows, they activate the environment with `.venv\Scripts\activate`.

On macOS, LightGBM may require the OpenMP runtime:

```bash
brew install libomp
```

### 2. Data preparation and validation

Users download the original datasets through the links in the [Datasets](#datasets) section and organize the raw files under `data/raw/<dataset>/`.

The dataset-specific adapters load original formats, preserve identifiers and timestamps, validate source attributes, and generate standardized Parquet files.

Users execute:

```bash
python -m scripts.prepare_data --dataset movielens-1m
python -m scripts.prepare_data --dataset retailrocket
python -m scripts.prepare_data --dataset amazon-video-games
```

The generated validation reports document interaction counts, duplicate observations, timestamp integrity, sparsity, and event distributions.

### 3. Exploratory analysis

The project provides three Jupyter notebooks containing dataset-specific distributions, diagnostics, visualizations, and interpretations.

Users launch JupyterLab with:

```bash
python -m jupyter lab
```

The analytical implementation uses DuckDB for scalable queries over Parquet data and Matplotlib for visualization.

**[Explore the exploratory analysis](reports/eda/README.md)**

### 4. Chronological preprocessing

Users construct globally chronological training, validation, and test partitions:

```bash
python -m scripts.prepare_modeling --dataset movielens-1m
python -m scripts.prepare_modeling --dataset retailrocket
python -m scripts.prepare_modeling --dataset amazon-video-games
```

The preprocessing module applies dataset-specific relevance definitions, train-only support filtering, historical-availability diagnostics, and leakage checks.

Each dataset produces partitioned Parquet files and a modeling manifest containing its effective temporal boundaries and configuration.

### 5. Candidate retrieval

The retrieval stage fits Popularity and sparse Item–Item kNN models using positive training interactions.

Users execute:

```bash
python -m scripts.run_retrieval fit --dataset movielens-1m
python -m scripts.run_retrieval fit --dataset retailrocket
python -m scripts.run_retrieval fit --dataset amazon-video-games
```

They evaluate candidate generation on chronological validation data:

```bash
python -m scripts.run_retrieval evaluate \
  --dataset movielens-1m \
  --split validation \
  --max-users 1000
```

The resulting artifacts preserve candidate provenance, retrieval scores, similarity indexes, and coverage diagnostics.

### 6. Supervised ranking

The ranking workflow constructs time-safe features and trains Logistic Regression, LightGBM Classifier, and LambdaMART using an internal chronological training protocol.

Users fit the models:

```bash
python -m scripts.run_ranking fit --dataset movielens-1m
python -m scripts.run_ranking fit --dataset retailrocket
python -m scripts.run_ranking fit --dataset amazon-video-games
```

They then generate external validation predictions:

```bash
python -m scripts.run_ranking evaluate --dataset movielens-1m
python -m scripts.run_ranking evaluate --dataset retailrocket
python -m scripts.run_ranking evaluate --dataset amazon-video-games
```

The workflow saves trained estimators, feature schemas, candidate scores, per-user evaluation metrics, and experiment manifests.


#### Retrieval Optimization and Ablation Studies

The project extends its validated two-stage recommendation benchmark with controlled experiments investigating candidate retrieval, model sensitivity, and feature contributions.

They compare candidate budgets of 100, 200, 500, and 1,000 items, alongside multiple retrieval strategies based on popularity, collaborative similarity, recency, and optional implicit matrix factorization.

The experiments also evaluate cold-start fallback behavior, the transfer of frozen rankers to deeper candidate pools, retrained feature-group ablations, and LambdaMART hyperparameter sensitivity.

The original statistical benchmark remains preserved as **Baseline v1**, with versioned configurations, aggregate evaluation reports, and SHA-256 artifact fingerprints.

All optimization experiments use chronological validation data. The final held-out test remains excluded from exploratory comparisons.

**[Explore retrieval optimization experiments](reports/optimization/README.md)**


### 7. Statistical benchmarking

The benchmark independently recalculates ranking metrics from saved predictions, verifies consistency with the ranking outputs, and generates statistical comparisons.

Users execute:

```bash
python -m scripts.benchmark --dataset movielens-1m
python -m scripts.benchmark --dataset retailrocket
python -m scripts.benchmark --dataset amazon-video-games
```

The resulting reports include:

- Ranking metrics and paired confidence intervals.
- Statistical comparisons against RRF.
- Candidate and catalog coverage.
- User-activity and cold-start diagnostics.
- Computational-cost and latency measurements.
- Dataset-specific experimental limitations.

The complete results are available under [`reports/benchmark/`](reports/benchmark/README.md).



### Retrieval optimization and ablation studies

The optimization experiments extend the frozen Baseline v1 using configurable candidate depths, additional retrieval sources, retrained feature ablations, and LambdaMART hyperparameter sensitivity.

Users reproduce the experiments with:

```bash
python -m scripts.run_optimization \
  --dataset movielens-1m \
  --experiment all
```

The same workflow supports `retailrocket` and `amazon-video-games`.

Implicit ALS is configured independently in `configs/optimization.toml` and requires the optional `implicit` dependency.

The experiment artifacts are stored under `data/processed/<dataset>/optimization/`, preserving the original ranking and benchmark outputs.

Users regenerate the complete visualization suite from the experimental CSV files:

```bash
python -m scripts.plot_optimization
```

The figures and aggregate analysis are published under [`reports/optimization/`](reports/optimization/README.md).

### Automated verification

The complete automated test suite has been executed successfully on macOS using Python 3.13.2.

**Verification result: 52 passed, 9 third-party deprecation warnings.**

```bash
python -m pytest tests/ -v
```

The tests cover ingestion, exploratory analysis, chronological preprocessing, retrieval, feature engineering, supervised ranking, statistical evaluation, experiment integrity, and optimization.







---

## Evaluation considerations

The benchmark uses a static window-start offline evaluation protocol. It measures the ability to recover observed-positive future interactions from candidate lists constructed using historical information.

This design supports controlled algorithmic comparisons but has important limitations.

**Observed interactions are incomplete relevance evidence.** Missing user–item interactions do not necessarily represent negative preferences. Offline Precision@K is therefore interpreted as an observed-hit proxy rather than an unbiased relevance estimate.

**The evaluation population is sampled.** Results condition on users with at least one observed-positive future target and do not represent every user in the source datasets.

**Statistical uncertainty is conditional.** Paired bootstrap intervals describe variability among the sampled evaluation users for fixed fitted models. They do not quantify variation across retraining runs or alternative temporal partitions.

**Cross-dataset values are not directly comparable.** The datasets differ in feedback mechanisms, relevance definitions, historical coverage, and candidate availability. Model comparisons are therefore interpreted within each dataset.

Finally, offline ranking improvements do not establish causal effects on click-through rate, purchases, revenue, retention, or user satisfaction.

---






## Production-oriented inference

The recommendation benchmark includes a FastAPI inference service that loads frozen training-time retrieval indexes and supervised rankers. Each request retrieves candidates, constructs the same 19 historical features used in training, and returns fresh Top-K recommendations from RRF, Logistic Regression, LightGBM Classifier, or LambdaMART.

The service exposes `GET /health`, `GET /models`, `POST /recommend`, and `GET /metrics`. It implements cold-start fallback, time-safe historical feature snapshots, model-bundle integrity checks, and aggregate in-process performance monitoring.

Reproducible bundles are generated independently for MovieLens, RetailRocket, and Amazon using the original Stage 03 training boundaries. No validation or final-test labels enter the serving artifacts. The default deployed methods reflect the Stage 06 validation findings; exploratory Stage 07 models are not automatically promoted.

```bash
python -m scripts.build_serving_bundle --dataset movielens-1m
python -m scripts.smoke_serving --dataset movielens-1m
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API is a functioning, locally deployable inference system based on **frozen historical snapshots**, rather than a continuously updated online feature store. Private user histories remain in local, gitignored bundles and are not embedded in Docker images.

**[Explore the inference API, setup and limitations](reports/serving/README.md)**



### Containerized model serving

The recommendation API is packaged as a Docker Compose service using a Python 3.12 runtime and pinned model-serving dependencies.

The deployment mounts the three frozen model bundles in read-only mode and exposes the application exclusively through `127.0.0.1:8000`.

**Docker build, container startup, and readiness have been verified.** The running service reports all three datasets loaded successfully.

The deployment supports reproducible functional verification through `scripts/verify_docker.py`, which exercises the real HTTP interface, cold-start fallback, historical-user retrieval, supervised reranking, input validation, and operational metrics.

Users start and validate the container using `docker compose up -d`, followed by `python -m scripts.verify_docker`.

The service uses fixed historical snapshots rather than live-updating profiles. It is designed for reproducible model-serving demonstrations and controlled engineering evaluations, not as a publicly deployed, continuously learning recommendation platform.

**[Explore the serving architecture, Docker verification, and deployment instructions](reports/serving/README.md)**

---


### Final evaluation and serving robustness

The project maintains a **validation-only, write-once model-selection protocol** for final held-out evaluation. It retains the original training-cutoff retrieval index and ranking models, freezes their artifact fingerprints, and requires an explicit Git-tagged release before accessing test outcomes. The final-test protocol selects RRF for MovieLens 1M and RetailRocket and Logistic Regression for Amazon Video Games, based on statistically supported differences against RRF in the frozen validation benchmark.

The containerized API can be assessed under reproducible local HTTP workloads, measuring P50/P95/P99 client latency, throughput, Docker cgroup memory, cold-start fallback, and invalid-request handling. Performance artifacts are kept distinct from offline recommendation quality metrics.

**[Final evaluation protocol and results](reports/final/README.md)** · **[Serving performance and robustness](reports/serving/README.md)**

> The final held-out evaluation is reported only after the locked, explicitly authorized release. Local HTTP load testing is not a public-service availability or latency SLO.


---

## Final evaluation and serving robustness (Stage 09)

**Current status (December 2026):** the validation-only model selection is frozen; the full automated suite passed (**74 tests, 10 non-blocking dependency deprecation warnings**); and the preflight passed **without reading held-out test labels**. The frozen selection is recorded in Git tag [`final-selection-v1`](reports/final/PROTOCOL.md) (commit `c93e459`). **Final-test results have not yet been released.**

| Dataset | Frozen method | Validation NDCG@10 |
|:--|:--|--:|
| MovieLens 1M | RRF | 0.298247 |
| RetailRocket | RRF | 0.004482 |
| Amazon Video Games | Logistic Regression | 0.013735 |

Selection is based exclusively on the immutable Stage 06 Baseline v1 validation comparisons. A supervised method is promoted only if it demonstrates a positive paired NDCG@10 improvement with a positive confidence-interval lower bound and a Holm-adjusted p-value below 0.05. Stage 07 exploratory retrieval variants are not promoted into this frozen final-test protocol.

The final evaluation reuses the original training-cutoff histories, retrieval indexes, feature contract, and fitted models. It performs **no training on validation** and reserves the held-out test set for a single explicitly authorized evaluation. The release procedure writes an exclusive attempt receipt before reading the test targets; a failed attempt cannot simply be rerun as a fresh test.

The Docker inference service has passed its end-to-end functional smoke test and a local-versus-Docker numerical parity check. Stage 09 adds independent HTTP load and resilience checks, measuring client-observed P50/P95/P99 latency, throughput, sampled container memory, and fallback behavior using only frozen historical snapshots and synthetic unknown users. These measurements do **not** consult final-test labels and do not constitute public-production latency SLAs.

**Reproduce the non-test checks:**

```bash
python -m pytest tests/ -v
python -m scripts.final_evaluation preflight
python -m scripts.verify_serving_robustness
python -m scripts.benchmark_serving --requests-per-dataset 200 --concurrency 1,4,8 --cold-fraction 0.25
python -m scripts.plot_final_evaluation
```

**Documentation:** [Frozen final-evaluation protocol](reports/final/PROTOCOL.md) · [Final evaluation and released results](reports/final/README.md) · [Serving evaluation](reports/serving/README.md).

> The final-test release is deliberately withheld until the non-test operational checks and the tagged preflight have passed. Do not use held-out outcomes to reselect models or adjust parameters.


---

## References

The benchmark's methodological design is informed by recent work on two-stage recommendation, rigorous offline evaluation, and reproducibility.

1. Huang, X., Lian, D., Chen, J., et al. (2023). **Cooperative Retriever and Ranker in Deep Recommenders.** *Proceedings of the ACM Web Conference 2023*, 1150–1161.  
   DOI: [10.1145/3543507.3583422](https://doi.org/10.1145/3543507.3583422)

2. Zhao, W. X., Lin, Z., Feng, Z., Wang, P., & Wen, J.-R. (2023). **A Revisiting Study of Appropriate Offline Evaluation for Top-N Recommendation Algorithms.** *ACM Transactions on Information Systems*, 41(2).  
   DOI: [10.1145/3545796](https://doi.org/10.1145/3545796)

3. Sun, Z., Fang, H., Yang, J., et al. (2023). **DaisyRec 2.0: Benchmarking Recommendation for Rigorous Evaluation.** *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 45(7), 8206–8226.  
   DOI: [10.1109/TPAMI.2022.3231891](https://doi.org/10.1109/TPAMI.2022.3231891)

4. Jannach, D., & Chen, L. (2026). **Improving Methodological Standards in Recommender Systems Offline Evaluation.** *ACM Transactions on Recommender Systems*, 4(3).  
   DOI: [10.1145/3800587](https://doi.org/10.1145/3800587)

5. Said, A., & Bellogín, A. (2026). **Reproducibility in Recommender Systems: A Survey.** *ACM Transactions on Recommender Systems*.  
   DOI: [10.1145/3831686](https://doi.org/10.1145/3831686)

---

<div align="center">

<sub>REPRODUCIBLE DATA SCIENCE · TWO-STAGE RECOMMENDATION · STATISTICAL EVALUATION</sub>

**[Exploratory Analysis](reports/eda/README.md)** · **[Experimental Benchmarks](reports/benchmark/README.md)**

</div>
