# Final Held-Out Evaluation — Released Results

**Status:** completed single authorized release · **Release:** 2026-12-01 21:54:32 UTC · **Selection:** `final-selection-v1` · **Evaluation population:** 1,000 observed-positive test users per dataset

[Project overview](../../README.md) · [Data science problem](../../docs/PROBLEM_FRAMING.md) · [Experimental design](../../docs/EXPERIMENTS.md) · [Locked protocol](protocol.md) · [Scientific interpretation](INTERPRETATION.md)

## Purpose and scope

This report presents the **one-time held-out evaluation of the methods selected exclusively from the frozen validation benchmark**. The original training-cutoff retrieval indexes, 19-feature schema, fitted rankers and user histories were retained. There was **no retraining with validation data**, and no user/catalog refresh between the original cutoff and the final test.

**Important:** the test evaluated **only the previously selected method for each dataset**. It was not used for another model search. Reported validation-to-test differences are descriptive comparisons of two temporal cohorts, not paired significance tests.

## Primary outcome: NDCG@10

| Dataset | Preselected method | Validation NDCG@10 | Held-out NDCG@10 | Test − validation | Relative change | Test 95% CI |
|:--|:--|--:|--:|--:|--:|:--|
| MovieLens 1M | RRF | 0.298247 | **0.243411** | −0.054836 | −18.4% | [0.227275, 0.259950] |
| RetailRocket | RRF | 0.004482 | **0.005970** | +0.001488 | +33.2% | [0.002637, 0.010040] |
| Amazon Video Games | Logistic Regression | 0.013735 | **0.004840** | −0.008895 | −64.8% | [0.002453, 0.007849] |

The 95% intervals use a **2,000-repetition user bootstrap on the test cohort**, conditional on the fixed trained model. They are intervals for the **test mean**, not for the validation-to-test gap. The apparent RetailRocket relative increase is from a very small absolute baseline and is not evidence of an online business improvement.

## Secondary ranking and retrieval outcomes

| Dataset | Recall@10 | MAP@10 | Observed Precision@10 | Candidate Recall | Frozen-catalog target eligibility | Fallback rate |
|:--|--:|--:|--:|--:|--:|--:|
| MovieLens | 0.056725 | 0.152423 | 0.227300 | **26.16%** | 99.82% | 37.80% |
| RetailRocket | 0.011950 | 0.004018 | 0.001500 | **2.94%** | 88.94% | **95.10%** |
| Amazon | 0.006548 | 0.002539 | 0.002800 | **2.64%** | **22.05%** | 42.40% |

**Definitions:** Candidate Recall is the share of observed-positive future items recovered anywhere in the retrieved candidate set. *Frozen-catalog target eligibility* is the proportion of positive test targets present among items known to the historical index. *Fallback rate* is the share of requests that report a fallback reason. All three datasets produced at least one candidate for each sampled user (**100% candidate-bearing user coverage**), which does **not** imply strong recommendation quality or personalization.

Observed Precision@10 is an **observed-hit proxy**: the data do not provide complete relevance judgments. The metrics do not measure CTR, revenue, retention or user satisfaction.

## History availability and cold start

| Dataset | Historically known users | NDCG@10: known users | Unknown users | NDCG@10: unknown users |
|:--|--:|--:|--:|--:|
| MovieLens | 623 | 0.206542 | 377 | 0.304338 |
| RetailRocket | 49 | 0.019384 | 951 | 0.005279 |
| Amazon | 602 | 0.005830 | 398 | 0.003343 |

The unknown-user and known-user cohorts are **observational subgroups**, not randomized assignments. Different target distributions may explain part of their NDCG differences. In Amazon, fallback also occurs for users known to the snapshot but lacking usable positive collaborative history.

## What can be concluded

- **MovieLens:** despite near-complete frozen-catalog eligibility (99.82%) and stable candidate recall relative to validation, held-out NDCG falls 18.4%. This flags ranking/cohort/temporal differences for investigation; it does not isolate the cause.
- **RetailRocket:** 95.1% of evaluated requests require fallback, exposing how limited user histories constrain personalization. Its positive relative NDCG change does not resolve the weak absolute ranking quality.
- **Amazon:** the decrease in catalog eligibility (61.61% on validation to 22.05% on test) and candidate recall (8.52% to 2.64%) substantially restricts the opportunity for any frozen-catalog ranker to retrieve future positives. This supports a catalog-availability diagnosis, **not** a causal proof of why the ranking score fell.

The held-out experiment did **not** measure RRF on Amazon test or other unselected alternatives. It would be incorrect to claim that a different ranker would have outperformed the preselected one on this test.

Read the separate [scientific interpretation](INTERPRETATION.md) for the full analysis of alternative explanations, limitations and future research directions.

## Provenance and reproducibility

| Evidence | File |
|:--|:--|
| Published aggregate metrics, dataset labels, cutoffs and checksums | [`final_results.json`](final_results.json) |
| Read-once attempt receipt | [`test_attempt.json`](test_attempt.json) |
| Validation-only method choices and input hashes | [`selection.lock.json`](selection.lock.json) |
| Human-readable selection rationale | [`validation_selection.md`](validation_selection.md) |
| Historical authorization and metric contract | [`protocol.md`](protocol.md) |
| Dataset-specific plots generated from aggregates | [`figures/`](figures/) |
| Frozen original validation baseline | [Baseline v1](../baselines/v1/README.md) |

The per-user test evaluation records remain local under `data/processed/<dataset>/final_test/` and should **not** be published. No future outcome labels are required to read or visualize the released aggregates.

**Maintenance note:** `python -m scripts.final_evaluation render` regenerates this README from aggregate JSON and may **overwrite editorial text**. Keep this report under Git version control. The scientific interpretation and protocol reside in independent Markdown files so their analysis and historical decisions remain available after any render operation. **Do not re-run the final-test release.**
