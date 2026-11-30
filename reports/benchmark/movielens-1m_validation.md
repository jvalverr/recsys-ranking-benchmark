# movielens-1m — Validation Benchmark

**Status:** Observational offline validation; final test not evaluated.

**Primary metric:** NDCG@10; **users:** 1,000; **bootstrap:** 2,000 paired user resamples.

## Ranking quality

| Method | Mean NDCG | 95% CI* | Catalog coverage@K |
|:--|--:|--:|--:|
| rrf | 0.2982 | [0.2818, 0.3143] | 3.25% |
| logistic | 0.2956 | [0.2792, 0.3117] | 3.60% |
| lightgbm_classifier | 0.2934 | [0.2776, 0.3093] | 6.30% |
| lambdamart | 0.2859 | [0.2698, 0.3021] | 7.23% |

## Paired differences versus RRF

| Model | Mean ΔNDCG | Bootstrap CI* | Holm-adjusted p† |
|:--|--:|--:|--:|
| logistic | -0.0027 | [-0.0061, +0.0006] | 0.2468 |
| lightgbm_classifier | -0.0048 | [-0.0109, +0.0009] | 0.2468 |
| lambdamart | -0.0124 | [-0.0189, -0.0061] | 0.0006 |

## Coverage and experimental scope

- Candidate recall (micro, sampled users): 26.22%.
- Users receiving at least one candidate: 100.00%.
- Targets present in the frozen retrieval catalog: 99.95%.
- Targets eligible under the seen-item policy: 99.95%.

## Segmented diagnostics

| Dimension | Segment | Users | RRF NDCG | LambdaMART NDCG |
|:--|:--|--:|--:|--:|
| activity_segment | 10+_events | 336 | 0.1829 | 0.1349 |
| activity_segment | new_user | 643 | 0.3632 | 0.3672 |
| personalization_segment | has_positive_train_history | 356 | 0.1805 | 0.1384 |
| personalization_segment | no_positive_train_history | 644 | 0.3634 | 0.3674 |
| target_availability_segment | all_targets_eligible | 975 | 0.2958 | 0.2840 |

## Computational cost

- Retrieval fitting elapsed (full pipeline): 0.410 s.
- Ranker training elapsed (full pipeline): 2.203 s.
- Retrieval artifact footprint: 0.85 MB.
- Ranking artifact footprint: 0.58 MB.

Warm per-query **reranking** latency (scoring plus ordering; excludes retrieval, feature construction, I/O and HTTP):

| Model | P50 (ms) | P95 (ms) | Calls |
|:--|--:|--:|--:|
| rrf | 0.011 | 0.017 | 300 |
| logistic | 0.233 | 0.241 | 300 |
| lightgbm_classifier | 0.320 | 0.381 | 300 |
| lambdamart | 0.326 | 0.377 | 300 |

## Statistical interpretation and limitations

* CIs are percentile bootstrap intervals; they condition on the sampled users and fitted models, and do not measure retraining uncertainty.
* † Paired sign-flip tests assume exchangeable signs under the null; Holm correction applies to the three predeclared NDCG comparisons **within this dataset**.
* Only users with at least one observed-positive future target entered the sampling frame. Missing interactions are not known negatives.
* Popularity and kNN stand-alone results from Stage 04 are **not** pooled into this ranking comparison because their samples may differ.
* Segments based on target eligibility are post-outcome diagnostic slices; they must not be turned into predictive features.
* Offline metrics cannot establish causal changes to clicks, revenue or transactions. No final-test metrics are reported here.

*Intervals use paired user-bootstrap percentile resampling.*

[Back to project](../../README.md)
