# Experimental design and results — full technical notes

This companion preserves methodological depth while the [root README](../README.md) highlights the core results and the functioning service. The experiments are designed around **chronological information availability**, **candidate recovery**, **ranking effectiveness** and **operational cost**.

## Datasets and label semantics

| Dataset | Approx. interactions | Users | Items | Label policy |
|:--|--:|--:|--:|:--|
| [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) | 1,000,209 | 6,040 | 3,706 | Explicit 1–5 ratings; ≥4 are relevant |
| [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) | 2,756,101 | 1,407,580 | 235,061 | Observed view, cart and transaction events are positives in the default policy |
| [Amazon Reviews 2023 — Video Games](https://amazon-reviews-2023.github.io/main.html) | 814,586 | 94,762 | 25,612 | Explicit 1–5 ratings; ≥4 are relevant |

Counts refer to the published MovieLens archive and the locally completed ingestion/validation reports for RetailRocket and Amazon. The exact 5-core provenance for Amazon was not independently verified. Missing interactions are not treated as confirmed dislikes.

## Leakage-safe study design

The preprocessing pipeline uses global timestamp cutoffs for train, validation and test (default requested proportions 70/15/15, adjusted to avoid splitting identical timestamps). Supervised ranker fitting also uses an inner chronological training window: earlier history fits retrieval and features, later labeled candidates fit the supervised rankers. The externally held-out window is excluded from fitting, retrieval and feature construction.

Stage 04 fuses non-personalized popularity and sparse Item–Item kNN with Reciprocal Rank Fusion, preserving per-source ranks, scores and candidate provenance. Stage 05 computes 19 time-safe features, with item/user IDs and future outcomes excluded from the model matrix. Stage 08 serving reconstructs those same features from an indexed SQLite snapshot; parity with Stage 05 was checked by an integration test.

## Stage 06 — Frozen Baseline v1 (validation)

All methods use the same fixed candidate pool within a dataset. Primary metric: NDCG@10, evaluated on 1,000 validation users each.

| Dataset | RRF | Logistic Regression | LightGBM classifier | LambdaMART | Candidate recall |
|:--|--:|--:|--:|--:|--:|
| MovieLens 1M | **0.2982** | 0.2956 | 0.2934 | 0.2859 | 26.22% |
| RetailRocket | 0.0045 | 0.0033 | **0.0047** | 0.0035 | 3.19% |
| Amazon Video Games | 0.0106 | **0.0137** | 0.0121 | 0.0123 | 8.52% |

Paired bootstrap and Holm-adjusted comparisons indicate a negative LambdaMART-minus-RRF effect for MovieLens (−0.0124 NDCG, adjusted p = 0.0006) and a positive Logistic-minus-RRF effect for Amazon (+0.0032, adjusted p = 0.0054). RetailRocket model differences are inconclusive. Source reports: [Baseline v1](../reports/baselines/v1/README.md) and [Statistical benchmark](../reports/benchmark/README.md).

## Stage 07 — Retrieval depth, recency and ALS (validation only)

Candidate budgets: 100, 200, 500 and 1,000. Retrieval sources include popularity, Item–Item kNN, recency-aware popularity, optional implicit ALS and fusion variants. The study also includes frozen ranker transfer, retrained feature-group ablations and LambdaMART sensitivity.

| Dataset | Baseline v1 recall | Deep RRF @1,000 | Best candidate recall @1,000 | Best retrieval variant |
|:--|--:|--:|--:|:--|
| MovieLens 1M | 26.22% | 83.30% | **83.54%** | RRF + Recent + ALS |
| RetailRocket | 3.19% | 12.00% | **12.52%** | RRF + ALS |
| Amazon Video Games | 8.52% | 21.55% | **25.55%** | RRF + Recent + ALS |

These improvements are not the isolated causal effect of increasing the candidate budget: method depth, source composition and fusion also change. Enlarging a candidate list does not automatically improve its Top-10 ordering.

MovieLens is strongly served by popularity: at 1,000 candidates, popularity alone retrieves approximately 83.21% of positives versus 83.54% for the best ALS fusion. RetailRocket's sparse history limits personalized ALS availability (5.2% user coverage for standalone ALS in the experiment). Amazon's Recent Popularity reaches 25.38% candidate recall, close to the best ALS fusion, at substantially less retrieval cost; however, its initial ranking NDCG differs from fusion, so the decision is not purely about recall.

Frozen ranker sensitivity is exploratory: MovieLens RRF remains ahead on a separate 200-user cohort; RetailRocket LightGBM/LambdaMART drop to NDCG=0 at certain deep pools; Amazon LightGBM reaches approximately 0.0212 NDCG at depth 1,000 in that cohort. Feature ablations show model-specific dependencies, not formally established universal feature importance.

| Dataset | Deep RRF retrieval P95 | Best-recall fusion P95 | Relative cost |
|:--|--:|--:|--:|
| MovieLens 1M | 0.86 ms | 3.10 ms | ~3.6× |
| RetailRocket | 0.63 ms | 20.98 ms | ~33.3× |
| Amazon Video Games | 0.69 ms | 11.24 ms | ~16.3× |

These are **retrieval-only** timings, not complete HTTP request latency. Full sensitivity plots and reports: [Stage 07 optimization](../reports/optimization/README.md).

## Stage 09 — One authorized held-out release

Selected **only on the Stage 06 validation evidence**: RRF for MovieLens, RRF for RetailRocket and Logistic Regression for Amazon. The tagged release (`final-selection-v1`) retained the original Stage 03 training-cutoff histories and Stage 05 models. There was **no refitting on validation data**. Exactly one held-out evaluation of 1,000 positive-target users per dataset was performed.

| Dataset | Frozen model | Validation NDCG@10 | Final test NDCG@10 | Test 95% CI | Catalog-target eligibility | Fallback |
|:--|:--|--:|--:|:--|--:|--:|
| MovieLens | RRF | 0.298247 | **0.243411** | [0.227275, 0.259950] | 99.82% | 37.80% |
| RetailRocket | RRF | 0.004482 | **0.005970** | [0.002637, 0.010040] | 88.94% | 95.10% |
| Amazon Games | Logistic | 0.013735 | **0.004840** | [0.002453, 0.007849] | 22.05% | 42.40% |

The test-minus-validation gaps are **descriptive**, between different temporal cohorts. Confidence intervals describe sampled-user variation in the test NDCG mean, **not** a paired significance test of the gap. The test did not compare alternative rankers post-selection.

Important diagnostics: MovieLens maintains near-total target eligibility and similar candidate recall yet its top-10 NDCG falls. RetailRocket has 951/1,000 users unknown to its historical training cutoff. Amazon has only 22.05% positive target eligibility and candidate recall of 2.64%, constraining any downstream ranker. The results support the importance of user/candidate availability and do **not** establish causal benefits of personalization or online product impact.

Full interpretation: [Scientific analysis](../reports/final/INTERPRETATION.md); source aggregates: [`final_results.json`](../reports/final/final_results.json); unchanged evaluation policy: [`protocol.md`](../reports/final/protocol.md).

## Operational serving evidence

The Docker API passed local functional tests and numerical parity against the development runtime. The independent localhost benchmark completed **1,800 successful HTTP calls**, using 200 requests per dataset per concurrency setting.

| Dataset/method | P95 at concurrency 1 | P95 at concurrency 4 | P95 at concurrency 8 |
|:--|--:|--:|--:|
| MovieLens/RRF | 3.56 ms | 17.11 ms | 199.66 ms |
| RetailRocket/RRF | 4.62 ms | 18.45 ms | 194.97 ms |
| Amazon/Logistic | 8.05 ms | 26.24 ms | 88.69 ms |

Throughput also fell at concurrency 8 compared with 4. These are one-run local observations and cannot determine production capacity or independent underlying causality. See [serving robustness report](../reports/serving/README.md) and its aggregate load-test files.

## Research references

1. Huang, X., et al. (2023), *Cooperative Retriever and Ranker in Deep Recommenders*, WWW. https://doi.org/10.1145/3543507.3583422
2. Zhao, W. X., et al. (2023), *A Revisiting Study of Appropriate Offline Evaluation for Top-N Recommendation Algorithms*, TOIS. https://doi.org/10.1145/3545796
3. Sun, Z., et al. (2023), *DaisyRec 2.0*, IEEE TPAMI. https://doi.org/10.1109/TPAMI.2022.3231891
4. Jannach, D. & Chen, L. (2026), *Improving Methodological Standards in Recommender Systems Offline Evaluation*, ACM TORS. https://doi.org/10.1145/3800587
5. Said, A. & Bellogín, A. (2026), *Reproducibility in Recommender Systems: A Survey*, ACM TORS. https://doi.org/10.1145/3831686
