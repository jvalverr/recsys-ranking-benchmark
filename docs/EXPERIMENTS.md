# Experimental Design and Findings

This document connects the problem statement to the reproducible experiments. It focuses on **data choices, information availability, candidate generation, model comparison, and generalization**, while the [root README](../README.md) provides a shorter portfolio overview.

[Problem framing](PROBLEM_FRAMING.md) · [Frozen validation reference](../reports/baselines/v1/README.md) · [Held-out results](../reports/final/README.md) · [Interpretation](../reports/final/INTERPRETATION.md)

## Dataset design and semantics

| Dataset | Interactions | Users | Items | Definition of a positive target |
|:--|--:|--:|--:|:--|
| [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) | 1,000,209 | 6,040 | 3,706 | Explicit rating ≥ 4 |
| [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) | 2,756,101 | 1,407,580 | 235,061 | Any observed view, add-to-cart or transaction in the default task |
| [Amazon Reviews 2023 — Video Games](https://amazon-reviews-2023.github.io/main.html) | 814,586 | 94,762 | 25,612 | Explicit rating ≥ 4 |

The source data represent approximately **4.57 million interactions**. MovieLens statistics refer to the published corpus; RetailRocket and Amazon figures reflect completed local ingestion reports. Different feedback types are **not equivalent**: missing events are not verified dislikes, and observed future positives provide incomplete relevance evidence. Amazon's precise 5-core filtering provenance has not been independently verified.

The ingestion pipeline validates schema and timestamps, preserves repeated events, normalizes timestamps to UTC, and produces standardized Parquet tables. EDA covers sparsity, feedback distribution, user/item concentration, time trends and cold start. See [EDA report](../reports/eda/README.md).

## Information availability and evaluation populations

**Outer split.** Globally chronological training, validation and final-test windows, initially configured at 70/15/15 and adjusted to keep identical timestamps together.

**Inner split.** A further training-period split builds supervised candidate groups and their historical features without consulting external validation labels.

**Snapshot consistency.** Retrieval, user histories, item recency and feature aggregates are computed from the permitted historical window; observed future outcomes are never predictive features. Item/user IDs and label-source indicators are excluded from the supervised feature matrix.

**Evaluation cohort.** The initial validation comparison and final test each use **1,000 deterministically selected users per dataset with at least one observed-positive target**. Users without candidates contribute zero metrics. The final cohort is sampled only after the exclusive test-release receipt is written.

**Final-model policy.** Models, candidate-generation rules, source artifacts and the original training-cutoff history are frozen. **No refit using validation interactions** and **no refresh of profiles or catalogs** is performed before the single final release. This makes the final evaluation a test of an *aging historical snapshot*, not a continuously updated service.

## Retrieval and candidate generation

The original two-source retrieval combines:

- **Popularity:** a global ranking and fallback for users with no usable collaborative history.
- **Sparse Item–Item kNN:** cosine-based co-occurrence similarities, support constraints and shrinkage to generate collaborative candidates.
- **Reciprocal Rank Fusion (RRF):** merges retrieval ranks without requiring calibrated cross-source scores.

Seen-item filtering, unique candidate IDs, source provenance and historical-seed diagnostics are preserved. The original ranking comparison holds the candidate pool fixed *within each dataset* so supervised-model differences are not confounded by different retrieval lists.

## Ranking and historical features

There are **19 permitted historical features**, including user activity and positive counts, observed history availability, item support/recency, popularity and kNN ranks/scores, fusion scores and simple interactions. The methods are:

| Method | Objective | Why compare it? |
|:--|:--|:--|
| **RRF** | Unsupervised retrieval-rank fusion | Strong, inexpensive non-ML baseline |
| **Logistic Regression** | Pointwise relevance classification | Simple supervised scorer and interpretability baseline |
| **LightGBM Classifier** | Nonlinear pointwise classification | Nonlinear feature interactions |
| **LambdaMART** | Groupwise learning-to-rank | Direct ranking-oriented supervision |

All supervised approaches see the same 19-feature schema and retrieved candidate representation. Missing future interactions can be used as *proxy negatives* during training but are not verified negative preferences.

## Frozen validation benchmark

The primary metric is **NDCG@10**, on 1,000 validation users per dataset. The following methods use matched candidate pools within a dataset.

| Dataset | RRF | Logistic Regression | LightGBM Classifier | LambdaMART | Candidate Recall |
|:--|--:|--:|--:|--:|--:|
| MovieLens 1M | **0.298247** | 0.295588 | 0.293435 | 0.285888 | 26.22% |
| RetailRocket | 0.004482 | 0.003296 | **0.004671** | 0.003466 | 3.19% |
| Amazon Video Games | 0.010580 | **0.013735** | 0.012143 | 0.012312 | 8.52% |

**Paired inference.** The comparison uses user-level bootstrap uncertainty (2,000 repetitions) and sign-flip tests (5,000 repetitions) with Holm correction for the three comparisons versus RRF.

- **MovieLens:** LambdaMART is worse than RRF by **0.01236 NDCG@10** (Holm-adjusted p ≈ 0.0006). No supervised method supports a positive improvement.
- **RetailRocket:** None of the supervised versus RRF comparisons is statistically supported under the declared rule.
- **Amazon:** Logistic Regression improves NDCG@10 by **0.003156** (**29.8% relative**) with positive paired confidence interval and Holm-adjusted p ≈ **0.0054**.

Bold identifies the numerically highest mean within each dataset; it is **not automatically a statistically justified winner**. The archive in [Baseline v1](../reports/baselines/v1/README.md) contains immutable configurations, source hashes, complete JSON summaries and a compact CSV leaderboard. The more extensive [benchmark report](../reports/benchmark/README.md) contains additional uncertainty and segmentation analysis.

## Retrieval sensitivity and model diagnostics

Additional **validation-only** experiments vary candidate depth (100, 200, 500, 1,000), recent popularity, optional implicit ALS, RRF variants, frozen-ranker transfer, feature-group ablations and LambdaMART hyperparameters.

| Dataset | Baseline candidate recall | Deep RRF @1,000 | Best observed recall @1,000 | Best variant |
|:--|--:|--:|--:|:--|
| MovieLens | 26.22% | 83.30% | **83.54%** | RRF + Recent Popularity + ALS |
| RetailRocket | 3.19% | 12.00% | **12.52%** | RRF + ALS |
| Amazon | 8.52% | 21.55% | **25.55%** | RRF + Recent Popularity + ALS |

**Interpretation:** larger and more diverse candidate pools expose more observed positives to potential reranking, but do not automatically improve the initial Top-10 ordering. These figures vary **depth, retrieval-source composition and fusion**, so they cannot be interpreted as an isolated causal effect of candidate budget.

MovieLens popularity alone achieves about 83.21% candidate recall at depth 1,000, close to the 83.54% of the best ALS fusion. In RetailRocket, standalone ALS covers only 5.2% of users in the optimization cohort. For Amazon, recent popularity achieves 25.38% recall, near the highest-coverage fusion, at substantially lower retrieval cost. The best fusion can still yield better initial NDCG, so candidate recall is **not** a complete decision rule.

Exploratory **200-user** frozen-ranker transfer and feature-ablation studies reveal distribution sensitivity: at deeper candidate pools some RetailRocket supervised rankers collapsed to NDCG@10 = 0 in that cohort; an Amazon LightGBM variant reached about 0.0212 on the 200-user validation cohort. **These exploratory findings were not promoted into the final locked protocol.**

### Cost scope for the retrieval variants

| Dataset | Deep RRF retrieval P95 | Highest-recall fusion retrieval P95 |
|:--|--:|--:|
| MovieLens | 0.86 ms | 3.10 ms |
| RetailRocket | 0.63 ms | 20.98 ms |
| Amazon | 0.69 ms | 11.24 ms |

These values time **full-depth retrieval generation**, excluding feature creation, reranking and HTTP. See [optimization report and plots](../reports/optimization/README.md).

## Locked held-out evaluation

Frozen validation-only model selection chose **RRF (MovieLens), RRF (RetailRocket) and Logistic Regression (Amazon)**. The single authorized test release on **2026-12-01 UTC** evaluated 1,000 deterministic positive-target test users per dataset without refitting or updating the original historical snapshots.

| Dataset | Selected model | Validation NDCG@10 | Held-out NDCG@10 | 95% test CI | Test candidate recall | Fallback |
|:--|:--|--:|--:|:--|--:|--:|
| MovieLens | RRF | 0.298247 | **0.243411** | [0.227275, 0.259950] | 26.16% | 37.80% |
| RetailRocket | RRF | 0.004482 | **0.005970** | [0.002637, 0.010040] | 2.94% | 95.10% |
| Amazon | Logistic Regression | 0.013735 | **0.004840** | [0.002453, 0.007849] | 2.64% | 42.40% |

The test-minus-validation change is a **descriptive generalization gap**, not a paired hypothesis test. Test confidence intervals describe user-bootstrap uncertainty in the **test mean**, not uncertainty in the gap.

The frozen catalog contains **99.82%**, **88.94%** and **22.05%** of observed-positive test targets for MovieLens, RetailRocket and Amazon, respectively. In RetailRocket, **951 of 1,000 test users** are unknown in the training-cutoff snapshot. These are central limitations on candidate generation and personalization.

The held-out test was **not used to try an alternative ranking model**, and the evaluation must not be repeated to select a retrospectively better method.

Read [released metrics](../reports/final/README.md), [scientific interpretation](../reports/final/INTERPRETATION.md) and the [locked protocol](../reports/final/protocol.md).

## What the metrics do—and do not—mean

- **NDCG@10 / MAP@10 / Recall@10:** quantify ranking of *observed positive* future targets, not true relevance for every unobserved item.
- **Observed Precision@10:** an observed-hit proxy, not an unbiased relevance or conversion-rate estimate.
- **Candidate Recall:** fraction of observed positive targets entering the retrieved pool, before reranking.
- **Catalog-target eligibility:** fraction of observed positive targets present in the **frozen retrieval catalog**; it is not the proportion of the entire catalog recommended.
- **User coverage:** fraction receiving any candidates; 100% does not imply meaningful or personalized recommendations.
- **Fallback rate:** fraction of requests reporting a fallback reason; does not establish failure of API availability.
- **Uncertainty:** user-bootstrap intervals condition on the fixed models and sampled users; they do not measure variation across retraining, new cutoffs, or online deployment.

## Reproduce and audit

1. [Complete reproducibility guide](REPRODUCIBILITY.md) — ingestion, EDA, temporal preprocessing, models, tests, reporting.
2. [Baseline metadata](../reports/baselines/v1/README.md) — archived validation summaries, config copies, hashes.
3. [Locked protocol](../reports/final/protocol.md) — once-only authorization and release provenance.
4. [Final evaluation artifacts](../reports/final/README.md) — published aggregates; per-user Parquet data stay private.
5. [Scientific interpretation](../reports/final/INTERPRETATION.md) — failure analysis and limits of causal claims.

The API's independent end-to-end tests, Docker parity and throughput measurements are documented in [serving operations](../reports/serving/README.md), not conflated with the offline modeling metrics.
