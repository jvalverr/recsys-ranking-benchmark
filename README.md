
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

The experimental results demonstrate that model complexity does not guarantee better ranking performance. Candidate availability, user history, and feedback characteristics materially influence the effectiveness of the final recommendation pipeline.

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

The benchmark evaluates **RRF and three supervised ranking models** using identical candidate pools and validation users within each dataset.

Each experiment includes 1,000 deterministically sampled users with at least one observed-positive target. The primary metric is NDCG@10, accompanied by Recall@10, MAP@10, observed-hit Precision@10, candidate coverage, and computational-cost measurements.

### Ranking effectiveness

| Dataset | RRF | Logistic | LightGBM | LambdaMART | Candidate Recall |
|:---|---:|---:|---:|---:|---:|
| **[MovieLens 1M](reports/benchmark/movielens-1m_validation.md)** | **0.2982** | 0.2956 | 0.2934 | 0.2859 | 26.22% |
| **[RetailRocket](reports/benchmark/retailrocket_validation.md)** | 0.0045 | 0.0033 | **0.0047** | 0.0035 | 3.19% |
| **[Amazon Video Games](reports/benchmark/amazon-video-games_validation.md)** | 0.0106 | **0.0137** | 0.0121 | 0.0123 | 8.52% |

*Values represent mean NDCG@10 over the sampled validation users. Bold values indicate the highest observed score within each dataset, not necessarily a statistically supported improvement.*

The results reveal distinct outcomes across the recommendation settings.

**MovieLens 1M — Simple ranking remains competitive.** RRF achieves the highest NDCG@10. The three supervised approaches do not improve the primary ranking metric, and LambdaMART exhibits a measurable degradation.

**RetailRocket — Candidate retrieval dominates the limitations.** LightGBM Classifier obtains the highest numerical NDCG@10, but the observed difference is small. Candidate Recall reaches only 3.19%, limiting the relevant items available to every ranking model.

**Amazon Video Games — Linear reranking provides measurable gains.** Logistic Regression achieves NDCG@10 of 0.0137 compared with 0.0106 for RRF, corresponding to approximately **29.8% relative improvement**.

The comparison demonstrates that greater model complexity does not automatically translate into stronger ranking performance.

### Statistical evidence

The evaluation uses **2,000 paired user-bootstrap resamples** to estimate 95% confidence intervals. Differences against RRF are assessed through paired sign-flip randomization tests with 5,000 replicates and Holm adjustment across the three predeclared NDCG comparisons within each dataset.

| Dataset | Comparison vs. RRF | Δ NDCG@10 | 95% CI for difference | Adjusted p |
|:---|:---|---:|:---|---:|
| MovieLens 1M | LambdaMART | −0.0124 | [−0.0189, −0.0061] | **0.0006** |
| RetailRocket | LightGBM Classifier | +0.0002 | [−0.0038, +0.0040] | 1.0000 |
| Amazon Video Games | Logistic Regression | +0.0032 | [+0.0012, +0.0054] | **0.0054** |

The evidence supports two findings under the experimental protocol.

First, LambdaMART performs worse than RRF on MovieLens 1M, with a paired confidence interval entirely below zero.

Second, Logistic Regression improves NDCG@10 on Amazon Video Games, with a positive paired confidence interval and a Holm-adjusted p-value below 0.01.

On RetailRocket, none of the supervised models demonstrates a statistically supported difference from RRF. The other comparisons on MovieLens and Amazon are likewise inconclusive under the applied procedure.

These results are conditional on the sampled users, fitted models, and exploratory statistical assumptions. They do not establish universal superiority of any ranking method.

### Candidate retrieval and coverage

A central finding is that **candidate availability constrains downstream ranking effectiveness**.

| Dataset | Candidate Recall | Target catalog coverage | User coverage |
|:---|---:|---:|---:|
| MovieLens 1M | 26.22% | 99.95% | 100% |
| RetailRocket | 3.19% | 92.67% | 100% |
| Amazon Video Games | 8.52% | 61.61% | 100% |

Candidate Recall measures the proportion of observed-positive targets retrieved before reranking. Target catalog coverage measures whether those targets are present in the fitted retrieval catalog.

Although all sampled users receive candidates, many positive targets remain unretrieved.

For MovieLens, nearly every target belongs to the training catalog, but candidate generation retrieves only about one-quarter of the observed positives.

For RetailRocket, most targets are catalog-available, yet candidate recall remains extremely low. The segment analysis identifies **929 users without retained training history** among the 1,000 evaluated users, highlighting the importance of non-personalized retrieval.

For Amazon, target catalog coverage of 61.61% introduces an additional limitation: a substantial proportion of relevant items is unavailable to the fitted retrieval index.

These findings explain why improving the second-stage ranker alone cannot solve the complete recommendation problem.

**A ranker cannot reorder relevant items that were never retrieved.**

### Computational efficiency

The benchmark measures warm, in-process reranking latency, including model scoring and candidate ordering.

| Dataset | RRF P95 | Logistic P95 | LightGBM P95 | LambdaMART P95 |
|:---|---:|---:|---:|---:|
| MovieLens 1M | 0.017 ms | 0.241 ms | 0.381 ms | 0.377 ms |
| RetailRocket | 0.012 ms | 0.241 ms | 0.411 ms | 0.397 ms |
| Amazon Video Games | 0.023 ms | 0.269 ms | 0.454 ms | 0.428 ms |

All learned rankers introduce additional scoring overhead relative to RRF.

Logistic Regression is the lowest-latency supervised approach in these experiments. Its improvement on Amazon therefore represents a favorable trade-off between ranking quality and reranking cost within the measured scope.

The reported latency excludes candidate retrieval, feature construction, data loading, and network overhead. Training elapsed times represent complete pipeline operations rather than isolated estimator fitting times.

### Interpretation

The experimental evidence highlights three practical conclusions.

**Retrieval quality is a major constraint.** Even strong ranking models cannot compensate for missing relevant candidates, particularly in sparse and cold-start settings.

**The learning objective is not sufficient to guarantee improvement.** LambdaMART optimizes a ranking-specific objective, yet it does not consistently outperform pointwise classification or RRF under the evaluated conditions.

**Statistical evidence and computational costs matter.** Small numerical improvements do not necessarily justify additional model complexity. Paired evaluation, uncertainty estimates, and latency measurements provide a stronger basis for comparing recommendation strategies.

The complete reports include model-specific confidence intervals, paired comparisons, user-activity segmentation, catalog coverage, inference timing, and experimental provenance.

**[Explore detailed benchmark results](reports/benchmark/README.md)**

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

### Automated verification

The implementation includes synthetic tests for data ingestion, validation, exploratory analysis, temporal partitioning, retrieval, ranking, and statistical evaluation.

Users execute the complete suite with:

```bash
python -m pytest tests/ -v
```

Experiment configurations, random seeds, temporal boundaries, artifact fingerprints, and statistical procedures are recorded to support reproducibility.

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
