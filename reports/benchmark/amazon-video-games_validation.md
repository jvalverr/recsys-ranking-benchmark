# amazon-video-games — Validation Benchmark

**Status:** Observational offline validation; final test not evaluated.

**Primary metric:** NDCG@10; **users:** 1,000; **bootstrap:** 2,000 paired user resamples.

## Ranking quality

| Method | Mean NDCG | 95% CI* | Catalog coverage@K |
|:--|--:|--:|--:|
| rrf | 0.0106 | [0.0070, 0.0149] | 2.81% |
| logistic | 0.0137 | [0.0097, 0.0183] | 6.74% |
| lightgbm_classifier | 0.0121 | [0.0084, 0.0164] | 6.68% |
| lambdamart | 0.0123 | [0.0087, 0.0164] | 5.77% |

## Paired differences versus RRF

| Model | Mean ΔNDCG | Bootstrap CI* | Holm-adjusted p† |
|:--|--:|--:|--:|
| logistic | +0.0032 | [+0.0012, +0.0054] | 0.0054 |
| lightgbm_classifier | +0.0016 | [-0.0027, +0.0058] | 0.9218 |
| lambdamart | +0.0017 | [-0.0029, +0.0063] | 0.9218 |

## Coverage and experimental scope

- Candidate recall (micro, sampled users): 8.52%.
- Users receiving at least one candidate: 100.00%.
- Targets present in the frozen retrieval catalog: 61.61%.
- Targets eligible under the seen-item policy: 61.61%.

## Segmented diagnostics

| Dimension | Segment | Users | RRF NDCG | LambdaMART NDCG |
|:--|:--|--:|--:|--:|
| activity_segment | 1-2_events | 186 | 0.0164 | 0.0115 |
| activity_segment | 10+_events | 87 | 0.0077 | 0.0055 |
| activity_segment | 3-9_events | 458 | 0.0097 | 0.0148 |
| activity_segment | new_user | 269 | 0.0089 | 0.0108 |
| personalization_segment | has_positive_train_history | 701 | 0.0115 | 0.0133 |
| personalization_segment | no_positive_train_history | 299 | 0.0085 | 0.0101 |
| target_availability_segment | all_targets_eligible | 391 | 0.0145 | 0.0177 |
| target_availability_segment | some_targets_not_eligible | 609 | 0.0080 | 0.0089 |

## Computational cost

- Retrieval fitting elapsed (full pipeline): 0.966 s.
- Ranker training elapsed (full pipeline): 4.115 s.
- Retrieval artifact footprint: 1.50 MB.
- Ranking artifact footprint: 0.58 MB.

Warm per-query **reranking** latency (scoring plus ordering; excludes retrieval, feature construction, I/O and HTTP):

| Model | P50 (ms) | P95 (ms) | Calls |
|:--|--:|--:|--:|
| rrf | 0.018 | 0.023 | 300 |
| logistic | 0.241 | 0.269 | 300 |
| lightgbm_classifier | 0.382 | 0.454 | 300 |
| lambdamart | 0.368 | 0.428 | 300 |

## Statistical interpretation and limitations

* CIs are percentile bootstrap intervals; they condition on the sampled users and fitted models, and do not measure retraining uncertainty.
* † Paired sign-flip tests assume exchangeable signs under the null; Holm correction applies to the three predeclared NDCG comparisons **within this dataset**.
* Only users with at least one observed-positive future target entered the sampling frame. Missing interactions are not known negatives.
* Popularity and kNN stand-alone results from Stage 04 are **not** pooled into this ranking comparison because their samples may differ.
* Segments based on target eligibility are post-outcome diagnostic slices; they must not be turned into predictive features.
* Offline metrics cannot establish causal changes to clicks, revenue or transactions. No final-test metrics are reported here.

*Intervals use paired user-bootstrap percentile resampling.*

[Back to project](../../README.md)
