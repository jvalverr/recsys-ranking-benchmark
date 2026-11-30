# Recommendation Benchmark Results

## Overview

The benchmark evaluates whether supervised ranking models improve recommendation quality over Reciprocal Rank Fusion (RRF).

They compare Logistic Regression, LightGBM Classifier, and LambdaMART using identical candidate pools, evaluation users, and chronological boundaries.

The evaluation uses saved validation artifacts from the retrieval and ranking stages. It does not retrain models or access the final test split.

## Evaluation Protocol

**Primary metric:** NDCG@10.

**Supporting metrics:**

- Observed Precision@10
- Recall@10
- MAP@10
- Candidate Recall
- User Coverage
- Catalog Coverage@10

The statistical analysis uses paired user-level bootstrap resampling to estimate confidence intervals.

They compare each learned model against RRF using paired sign-flip tests, with Holm adjustment across the three primary NDCG comparisons within each dataset.

## Benchmark Reports

The following reports are generated after successful execution:

| Dataset | Validation report |
|---|---|
| MovieLens 1M | [MovieLens benchmark](movielens-1m_validation.md) |
| RetailRocket | [RetailRocket benchmark](retailrocket_validation.md) |
| Amazon Video Games | [Amazon benchmark](amazon-video-games_validation.md) |

The reports contain aggregate statistics and do not expose individual user identifiers.

## Segmented Analysis

The experiments distinguish users according to their training histories:

- Previously unseen users
- Users with 1–2 training interactions
- Users with 3–9 training interactions
- Users with 10 or more training interactions

They also distinguish whether users have positive training interactions and whether future positive targets belong to the eligible retrieval catalog.

Segments below the configured minimum population are omitted from published comparisons.

## Computational Cost

The benchmark reports:

- Retrieval fitting elapsed time
- Ranking pipeline training elapsed time
- Persisted artifact sizes
- Per-query warm reranking latency (P50 and P95)

The latency measurements include model scoring and ordering but exclude candidate retrieval, feature construction, disk I/O, and network overhead.

Training times represent pipeline-level measurements rather than isolated estimator fitting times.

## Interpretation

The benchmark uses observed user–item interactions as relevance evidence.

They do not interpret unobserved items as confirmed negative preferences.

The user-level bootstrap conditions on the sampled evaluation cohort and fitted models. The resulting confidence intervals do not quantify uncertainty arising from retraining models on different datasets or time windows.

The paired tests are exploratory and depend on their stated randomization assumptions.

Results from different datasets should not be combined into a single leaderboard because their feedback mechanisms and evaluation populations differ.

Offline improvements do not establish causal increases in engagement, purchases, revenue, or other business outcomes.

## Reproducibility

Users execute the evaluation from the repository root:

```bash
python -m scripts.benchmark --dataset movielens-1m
python -m scripts.benchmark --dataset retailrocket
python -m scripts.benchmark --dataset amazon-video-games
```

They reproduce the benchmark using the fixed configuration stored in `configs/evaluation.toml`.

Generated per-user outputs remain under the gitignored `data/processed/` directory.

The published Markdown reports contain aggregate evidence only.

[Back to the main project](../../README.md)


