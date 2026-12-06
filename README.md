<div align="center">

<sub>APPLIED MACHINE LEARNING · RECOMMENDER SYSTEMS · ML ENGINEERING</sub>

# Recommender Systems: From Retrieval to Learning-to-Rank

**From 4.57M public interaction records to a rigorously evaluated recommendation pipeline and a working Dockerized inference API.**

[![CI](https://github.com/jvalverr/recsys-ranking-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/jvalverr/recsys-ranking-benchmark/actions/workflows/ci.yml)
![Datasets](https://img.shields.io/badge/Datasets-3-58697D?style=flat-square)
![Ranking methods](https://img.shields.io/badge/Ranking_methods-4-58697D?style=flat-square)
![Docker](https://img.shields.io/badge/Serving-Docker%20%2B%20FastAPI-287F70?style=flat-square)

**Research:** +29.8% validation NDCG@10 on Amazon (Logistic vs RRF) · **Engineering:** 1,800/1,800 HTTP requests succeeded · **Quality:** 74 tests passed

[**Stage 1: Machine Learning**](#machine-learning) · [**Stage 2: API and Docker**](#api-and-docker)

</div>

> **Project objective.** Determine when supervised learning-to-rank improves on simpler retrieval strategies, then deliver the selected models through a reproducible inference service. Results include successful implementations **and** failure modes under chronological distribution shift.

## Machine Learning

**What was built:** a complete experimental [data science pipeline](docs/PROBLEM_FRAMING.md) covering data ingestion, chronological preprocessing, candidate retrieval, supervised ranking, statistical comparison, and a single locked held-out evaluation.

| Workstream | Implementation and evidence |
|:--|:--|
| **Data and evaluation design** | Three public datasets, approximately **4.57M source interactions**; standardized UTC/Parquet data, exploratory analysis, chronological train/validation/test partitions, and leakage checks. |
| **Candidate retrieval** | Popularity and sparse **Item–Item kNN**, combined using **Reciprocal Rank Fusion (RRF)**, with seen-item filtering and cold-start fallback. |
| **Learning-to-rank** | **19 historical features**; Logistic Regression, LightGBM Classifier and LambdaMART, compared against RRF on matching candidate sets. |
| **Experimental optimization** | Candidate depths of 100–1,000, recency-weighted popularity, optional implicit ALS, feature ablations and ranking sensitivity—explored on validation only. |
| **Statistical and final evaluation** | Paired bootstrap analysis and Holm-adjusted comparisons; model choice frozen at Git tag `final-selection-v1`, followed by **one authorized held-out test** (1,000 users per dataset). |

### Experimental results — visible evidence

| Dataset | Model chosen on validation | Validation NDCG@10 | Held-out NDCG@10 | Test candidate recall | Test fallback |
|:--|:--|--:|--:|--:|--:|
| [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) | RRF | 0.298247 | **0.243411** | 26.16% | 37.80% |
| [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) | RRF | 0.004482 | **0.005970** | 2.94% | 95.10% |
| [Amazon Video Games](https://amazon-reviews-2023.github.io/main.html) | Logistic Regression | 0.013735 | **0.004840** | 2.64% | 42.40% |

![Final evaluation across three datasets: NDCG, candidate recall, catalog eligibility and fallback](docs/assets/results-overview.svg)

**What these results demonstrate:**

- **Evidence-based model selection.** On Amazon validation, Logistic Regression improved NDCG@10 by **29.8% over RRF** (Holm-adjusted *p* = 0.0054). This was a **validation result**, not a claim of improvement on the held-out test.
- **Retrieval is an important bottleneck.** In exploratory validation, increasing candidate depth and adding retrieval sources raised Amazon candidate recall from **8.52%** (baseline pool) to **25.55%** (best expanded pool). These were different retrieval configurations, **not** the frozen final-test system.
- **Generalization is not guaranteed.** Relative held-out NDCG changed by **−18.4%** on MovieLens, **+33.2%** on RetailRocket (from a very low base), and **−64.8%** on Amazon. RetailRocket had **95.1% fallback**, while only **22.05%** of Amazon test-positive targets belonged to the frozen catalog.

The final release evaluated **only the methods selected before accessing test labels**. These are offline observed-interaction metrics, not measured improvements in revenue, CTR or user satisfaction. Absolute scores are not directly comparable across datasets.

**Evidence and methodology:** [Data science problem](docs/PROBLEM_FRAMING.md) · [Experimental design](docs/EXPERIMENTS.md) · [Baseline v1](reports/baselines/v1/README.md) · [Locked protocol](reports/final/protocol.md) · [Final results](reports/final/README.md) · [Scientific interpretation](reports/final/INTERPRETATION.md).

---

## API and Docker

**What was delivered:** a working FastAPI recommendation service with **three integrity-verified model bundles**, loading frozen retrieval indexes, user-history snapshots and fitted ranking models to produce **new Top-K rankings on each request**—not precomputed validation predictions.

| Engineering component | Delivered capability |
|:--|:--|
| **Model packaging** | Three dataset-specific, integrity-checked serving bundles; immutable SQLite historical profiles and a consistent **19-feature inference contract**. |
| **Inference API** | `GET /health`, `GET /models`, `POST /recommend`, `GET /metrics`; ranking methods, retrieval provenance, candidate counts and fallback diagnostics. |
| **Containerization** | Docker Compose with a read-only bundle mount, non-root process and localhost-only port mapping (`127.0.0.1:8000`). Private datasets are not baked into the image. |
| **Verification** | Real HTTP smoke tests, known-user collaborative retrieval, cold-start behavior, supervised scoring and **numerical parity between local and Docker inference**. |
| **CI and observability** | GitHub Actions for synthetic-fixture tests and image build; process-local metrics plus an independent HTTP latency, throughput, memory and robustness benchmark. |

### Watch the request-to-ranking demonstration

![Working recommendation flow: request, retrieval, ranking and response](docs/assets/serving-flow.gif)

*The included GIF is an anonymized replay of an observed API response. The demo script can refresh it from a live Docker request for a historical user, clearly labeling the capture source.*

### Operational results — actual HTTP requests

An independent localhost benchmark sent **200 requests per dataset at each concurrency level** (1, 4 and 8), with **1,800 successful responses and zero HTTP errors**.

| Frozen serving method | HTTP P95, concurrency 1 | Throughput, concurrency 4 | HTTP P95, concurrency 8 |
|:--|--:|--:|--:|
| MovieLens · RRF | **3.56 ms** | **370.67 req/s** | 199.66 ms |
| RetailRocket · RRF | **4.62 ms** | **408.57 req/s** | 194.97 ms |
| Amazon · Logistic Regression | **8.05 ms** | **212.58 req/s** | 88.69 ms |

**Engineering takeaway:** the service is demonstrably functional and reproducible, while throughput deterioration and P95 spikes at concurrency 8 reveal an important scaling limitation. These measurements are **single-run local benchmarks**, not production SLOs or internet-facing performance claims. [Serving report](reports/serving/README.md).

### Run the project

**1. Install and verify the code** (no source datasets required for fixture-based tests):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest tests/ -q
python -m scripts.plot_portfolio_results
```

**2. Start real model serving.** First download the public datasets and generate the three training artifacts and serving bundles as described in the [reproducibility guide](docs/REPRODUCIBILITY.md). Bundles are intentionally excluded from Git.

```bash
docker compose up --build -d
python -m scripts.verify_docker
python -m scripts.verify_docker_parity
```

**3. Request recommendations** from the running container:

```bash
curl -sS -X POST http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"dataset":"movielens-1m","user_id":"__portfolio_cold_start__","model":"rrf","top_k":5}'
```

The response returns ranked item IDs and scores, retrieval sources, historical-user information and fallback diagnostics. The example deliberately demonstrates **cold-start fallback**, not personalized recommendations.

**4. Capture a personalized API demo** from a user with historical interactions:

```bash
python -m scripts.portfolio_demo \
  --dataset amazon-video-games --model logistic --user-mode known
```

This regenerates `docs/assets/serving-flow.gif` from a real HTTP response without publishing the user's identity. [Demo instructions](docs/PORTFOLIO_DEMO.md).

**Scope and limitations.** Serving uses **frozen historical snapshots**, not live profiles, continuous retraining or dynamic catalog updates. The Docker image runs Python 3.12 and was empirically checked against models built in the Python 3.13.2 development environment; cross-version persistence is not guaranteed in general. CI builds the image without private datasets, while full model-serving verification uses locally generated bundles.

**Technical documentation:** [Architecture and serving evidence](reports/serving/README.md) · [Docker deployment](docs/DEPLOYMENT.md) · [CI and testing](docs/CI_AND_TESTING.md) · [Demo guide](docs/PORTFOLIO_DEMO.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [GitHub Actions workflow](.github/workflows/ci.yml).

---

<div align="center">

**Two deliverables. One reproducible workflow.**  
*Machine learning research → evaluated models → deployed inference → measured engineering trade-offs.*

</div>
