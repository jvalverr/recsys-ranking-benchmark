# Baseline v1 — Frozen Validation Benchmark

**Purpose:** preserve the original, validation-only reference against which later retrieval experiments and the preselected final evaluation can be understood.

[Project overview](../../../README.md) · [Experimental design](../../../docs/EXPERIMENTS.md) · [Final released results](../../final/README.md)

## Why this reference exists

This directory archives the **original ranking comparison before subsequent optimization experiments**. It establishes which methods were competitive at a fixed historical cutoff and matched candidate pool within each dataset. Its JSON summaries, TOML configuration snapshots and original source fingerprints are historical evidence, not numbers to update after viewing later outcomes.

**This is a validation benchmark, not a final-test report.** No final-test outcomes were used in its original method comparison.

## Validation leaderboard

**Primary metric:** mean NDCG@10 across 1,000 deterministic, observed-positive validation users per dataset. A larger score is better; datasets have different feedback semantics and are **not directly comparable**.

| Dataset | RRF | Logistic Regression | LightGBM Classifier | LambdaMART | Candidate Recall |
|:--|--:|--:|--:|--:|--:|
| MovieLens 1M | **0.298247** | 0.295588 | 0.293435 | 0.285888 | 26.22% |
| RetailRocket | 0.004482 | 0.003296 | **0.004671** | 0.003466 | 3.19% |
| Amazon Video Games | 0.010580 | **0.013735** | 0.012143 | 0.012312 | 8.52% |

Bold indicates the **largest observed mean**, not automatically a statistically supported improvement.

## Paired comparisons against RRF

The statistical benchmark uses user-level paired confidence intervals and sign-flip tests, with **Holm correction across the three supervised comparisons within each dataset**.

| Dataset | Comparison | Mean NDCG@10 difference | Holm-adjusted p | Interpretation |
|:--|:--|--:|--:|:--|
| MovieLens | LambdaMART − RRF | −0.012360 | 0.0006 | Evidence of worse ranking than RRF |
| RetailRocket | LightGBM Classifier − RRF | +0.000189 | 1.0000 | Numerically higher, not statistically supported |
| Amazon | Logistic Regression − RRF | +0.003156 | 0.0054 | Supported supervised improvement; **+29.8% relative** |

Other supervised comparisons did not establish positive improvement over RRF at the declared α = 0.05 threshold. The original JSON summaries include the complete confidence intervals, sign-flip results, segmentation and other metrics.

**Selection implication:** the eventual final-test protocol preserved RRF for MovieLens and RetailRocket, and Logistic Regression for Amazon. This choice was derived from the **frozen validation reports**, not the subsequent held-out results.

## Candidate availability at the original cutoff

| Dataset | Positive targets retrieved | Candidate Recall | Positive targets eligible in frozen catalog |
|:--|--:|--:|--:|
| MovieLens | 16,759 / 63,923 | 26.22% | 99.95% |
| RetailRocket | 43 / 1,350 | 3.19% | 92.67% |
| Amazon | 260 / 3,053 | 8.52% | 61.61% |

These data highlight a key structural limitation: **the ranker cannot correctly order a future positive that retrieval fails to include**. Candidate Recall uses all observed-positive targets in the evaluation cohort as its denominator. Catalog-target eligibility refers to whether those targets exist in the frozen retrieval catalog, not the percentage of all catalog items ever recommended.

## Reranking-only computational cost

The following values are **warm, in-process reranking P95**, measured on 100 sampled queries with repeated timings. They **exclude retrieval, historical feature construction and HTTP transport**.

| Dataset | RRF | Logistic Regression | LightGBM Classifier | LambdaMART |
|:--|--:|--:|--:|--:|
| MovieLens | 0.017 ms | 0.241 ms | 0.381 ms | 0.377 ms |
| RetailRocket | 0.012 ms | 0.241 ms | 0.411 ms | 0.397 ms |
| Amazon | 0.023 ms | 0.269 ms | 0.454 ms | 0.428 ms |

For full-depth retrieval cost and complete client-observed HTTP latency, consult the [optimization report](../../optimization/README.md) and [serving report](../../serving/README.md), respectively. These latency scopes should not be combined as if they were measured by the same benchmark.

## Archived evidence and provenance

| File | Role |
|:--|:--|
| [`manifest.json`](manifest.json) | Baseline identity, original Git revision, source paths and SHA-256 fingerprints |
| [`metrics.csv`](metrics.csv) | Compact validation leaderboard across datasets and ranking methods |
| [`summaries/movielens-1m.json`](summaries/movielens-1m.json) | Full MovieLens aggregate validation summary |
| [`summaries/retailrocket.json`](summaries/retailrocket.json) | Full RetailRocket aggregate validation summary |
| [`summaries/amazon-video-games.json`](summaries/amazon-video-games.json) | Full Amazon aggregate validation summary |
| [`configs/`](configs/) | Frozen copies of the modeling, retrieval, ranking and evaluation TOML configurations |

`manifest.json` preserves fingerprints of the original source code, configurations, fit manifests, and aggregate reports. The archived summaries and config files are checked against those originals. The explanatory text in this README may be reorganized, but **do not regenerate or edit the archived JSON, CSV, TOML snapshots or manifest to match later experiments**.

Original source datasets and per-user interactions are intentionally not distributed in this folder. Reproducibility requires acquiring the public datasets and the historical code/configurations described in the [reproducibility guide](../../../docs/REPRODUCIBILITY.md).

## Reading the later evidence without rewriting history

- [Retrieval sensitivity and optimization](../../optimization/README.md) — exploratory, validation-only variations of depth, sources, fusion and learned rankers.
- [Locked evaluation protocol](../../final/protocol.md) — original rule used to choose the final method without reading the test outcomes.
- [Final held-out evaluation](../../final/README.md) — separately published single-release metrics.
- [Scientific interpretation](../../final/INTERPRETATION.md) — generalization changes, catalog eligibility and cold-start limitations.

The final results do **not** supersede or revise the historical validation benchmark; they test the preselected frozen policy in a later time window.
