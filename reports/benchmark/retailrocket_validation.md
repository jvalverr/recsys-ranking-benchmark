# retailrocket — Validation Benchmark

**Status:** Observational offline validation; final test not evaluated.

**Primary metric:** NDCG@10; **users:** 1,000; **bootstrap:** 2,000 paired user resamples.

## Ranking quality

| Method | Mean NDCG | 95% CI* | Catalog coverage@K |
|:--|--:|--:|--:|
| rrf | 0.0045 | [0.0017, 0.0079] | 0.11% |
| logistic | 0.0033 | [0.0012, 0.0060] | 0.18% |
| lightgbm_classifier | 0.0047 | [0.0018, 0.0083] | 0.18% |
| lambdamart | 0.0035 | [0.0010, 0.0067] | 0.18% |

## Paired differences versus RRF

| Model | Mean ΔNDCG | Bootstrap CI* | Holm-adjusted p† |
|:--|--:|--:|--:|
| logistic | -0.0012 | [-0.0040, +0.0012] | 1.0000 |
| lightgbm_classifier | +0.0002 | [-0.0038, +0.0040] | 1.0000 |
| lambdamart | -0.0010 | [-0.0044, +0.0025] | 1.0000 |

## Coverage and experimental scope

- Candidate recall (micro, sampled users): 3.19%.
- Users receiving at least one candidate: 100.00%.
- Targets present in the frozen retrieval catalog: 92.67%.
- Targets eligible under the seen-item policy: 92.67%.

## Segmented diagnostics

| Dimension | Segment | Users | RRF NDCG | LambdaMART NDCG |
|:--|:--|--:|--:|--:|
| activity_segment | 1-2_events | 47 | 0.0092 | 0.0198 |
| activity_segment | new_user | 929 | 0.0029 | 0.0002 |
| personalization_segment | has_positive_train_history | 71 | 0.0247 | 0.0466 |
| personalization_segment | no_positive_train_history | 929 | 0.0029 | 0.0002 |
| target_availability_segment | all_targets_eligible | 907 | 0.0049 | 0.0038 |
| target_availability_segment | some_targets_not_eligible | 93 | 0.0000 | 0.0000 |

## Computational cost

- Retrieval fitting elapsed (full pipeline): 5.067 s.
- Ranker training elapsed (full pipeline): 11.485 s.
- Retrieval artifact footprint: 3.95 MB.
- Ranking artifact footprint: 0.58 MB.

Warm per-query **reranking** latency (scoring plus ordering; excludes retrieval, feature construction, I/O and HTTP):

| Model | P50 (ms) | P95 (ms) | Calls |
|:--|--:|--:|--:|
| rrf | 0.010 | 0.012 | 300 |
| logistic | 0.229 | 0.241 | 300 |
| lightgbm_classifier | 0.368 | 0.411 | 300 |
| lambdamart | 0.337 | 0.397 | 300 |

## Statistical interpretation and limitations

* CIs are percentile bootstrap intervals; they condition on the sampled users and fitted models, and do not measure retraining uncertainty.
* † Paired sign-flip tests assume exchangeable signs under the null; Holm correction applies to the three predeclared NDCG comparisons **within this dataset**.
* Only users with at least one observed-positive future target entered the sampling frame. Missing interactions are not known negatives.
* Popularity and kNN stand-alone results from Stage 04 are **not** pooled into this ranking comparison because their samples may differ.
* Segments based on target eligibility are post-outcome diagnostic slices; they must not be turned into predictive features.
* Offline metrics cannot establish causal changes to clicks, revenue or transactions. No final-test metrics are reported here.

*Intervals use paired user-bootstrap percentile resampling.*

[Back to project](../../README.md)
