# Scientific Interpretation — Temporal Generalization and Retrieval Limits

**Evidence base:** the published, one-time held-out release of **2026-12-01 UTC** and the frozen validation benchmark. This document analyzes **aggregate outcomes already released**, without accessing individual test targets or changing method selection.

[Final results](README.md) · [Locked protocol](protocol.md) · [Problem framing](../../docs/PROBLEM_FRAMING.md) · [Experimental design](../../docs/EXPERIMENTS.md)

## Executive finding

The project successfully implemented and served a reproducible two-stage recommendation workflow. However, **prediction quality did not generalize uniformly** from validation to later interactions. The strongest scientific lesson is that the quality of a reranker is bounded by **historical user availability, catalog eligibility, and candidate retrieval**.

The frozen-history policy is deliberately conservative: fitted indexes and feature snapshots are not refreshed with validation-period interactions before the test. Accordingly, the experiment measures the behavior of an **aging snapshot**, not that of a continually refreshed production recommender.

## Out-of-time ranking performance

| Dataset | Frozen method | Validation NDCG@10 | Test NDCG@10 | Absolute change | Relative change | 95% test CI |
|:--|:--|--:|--:|--:|--:|:--|
| MovieLens | RRF | 0.298247 | 0.243411 | −0.054836 | **−18.4%** | [0.227275, 0.259950] |
| RetailRocket | RRF | 0.004482 | 0.005970 | +0.001488 | **+33.2%** | [0.002637, 0.010040] |
| Amazon | Logistic Regression | 0.013735 | 0.004840 | −0.008895 | **−64.8%** | [0.002453, 0.007849] |

These changes are **descriptive gaps between separate chronological evaluation cohorts**. The user-bootstrap confidence intervals quantify uncertainty in the test means for fixed models; they do **not** establish whether the validation-to-test changes are statistically significant. NDCG values across datasets are not directly comparable because the datasets and positive-event definitions differ.

## The retrieval opportunity funnel

A positive future interaction can contribute to Top-10 ranking quality only when several preconditions hold:

1. **Catalog eligibility:** the target item already exists in the frozen model's candidate catalog.
2. **Candidate retrieval:** the system actually retrieves that eligible item for the user.
3. **Top-10 placement:** the selected ranking method places the item among the ten returned results.
4. **Observed evaluation:** the interaction is among the incomplete set of observed-positive future labels.

The first two conditions create an upstream ceiling on the opportunities available to any downstream reranker. They are useful diagnostics but **do not by themselves explain every change in NDCG**, which also depends on target counts and positions.

| Dataset | Candidate Recall (validation → test) | Positive target eligibility (validation → test) | Fallback (test) |
|:--|:--|:--|--:|
| MovieLens | 26.22% → 26.16% | 99.95% → 99.82% | 37.80% |
| RetailRocket | 3.19% → 2.94% | 92.67% → 88.94% | **95.10%** |
| Amazon | 8.52% → 2.64% | 61.61% → **22.05%** | 42.40% |

**Catalog eligibility is not catalog-wide coverage:** it measures which **positive evaluation targets** were present in the frozen item universe. Similarly, **Candidate Recall** measures the fraction of those observed positives inside candidate pools, not the fraction of all items retrieved.

## MovieLens: stable retrieval eligibility, lower Top-10 ranking

MovieLens held-out NDCG@10 fell from 0.298247 to 0.243411, while the target catalog remained nearly fully eligible and Candidate Recall changed little. The reduction therefore does **not** coincide with a comparable decline in overall retrieval availability.

Other explanations remain plausible: variation in target composition and count, temporal change in popularity/preference patterns, or different placement of the retrieved positives near the top. These are **hypotheses**, not identified causal mechanisms.

In the final cohort, 623 users were known to the training-cutoff snapshot (NDCG@10 = 0.206542) and 377 were unknown (NDCG@10 = 0.304338). Known users had higher candidate recall than unknown users, yet lower observed NDCG. This is an important warning against inferring that personalization is worse than popularity from **nonrandom subgroups**.

## RetailRocket: an evaluation dominated by cold start

Only **49 of 1,000** tested users were known to the frozen training histories. The remaining **951 users** were unknown and required fallback. Overall fallback reached **95.10%**. Most of this test cannot demonstrate the effectiveness of a personalized collaborative strategy because the information needed to personalize is absent.

The final RRF NDCG@10 increased from 0.004482 to 0.005970, a relative change of +33.2% but an **absolute increase of only 0.001488**. The absolute outcome remains weak and the interval [0.002637, 0.010040] is broad relative to its mean. Treating this number as a large real-world improvement would be misleading.

Known users achieved NDCG@10 of 0.019384 versus 0.005279 for unknown users, but the known subgroup is small and the comparison is observational. The appropriate takeaway is **population availability and fallback**, not a causal personalization estimate.

## Amazon: a sharp reduction in future-item eligibility

Amazon is the clearest deterioration: NDCG@10 fell **64.8% relative**, from 0.013735 in validation to 0.004840 on test. The frozen catalog contained **61.61%** of observed-positive validation targets but only **22.05%** of the later positive test targets. Candidate Recall also fell sharply, **8.52% → 2.64%**.

This makes item eligibility and candidate retrieval prominent, **measured upstream constraints**. A ranker cannot place an out-of-catalog item in the Top 10. The results are **consistent with** significant catalog/time-window changes, but they do not isolate a causal mechanism without additional evidence.

Logistic Regression was selected because it achieved a supported **+29.8% relative improvement over RRF on validation** (Holm-adjusted p ≈ 0.0054). **No RRF-on-test counterfactual was measured** in the final protocol. Therefore, the evidence does not show that the validation selection was wrong, or that RRF would have beaten Logistic Regression on the held-out window.

## Methodological constraints and threats to validity

- **Incomplete relevance:** observed events or high ratings do not enumerate everything the user would appreciate. Precision is an observed-hit proxy, not click-through rate.
- **Positive-target-user sampling:** both the validation and the single final release focus on users with at least one positive target, not all users in a live product.
- **Fixed-model bootstrap:** uncertainty is computed over sampled users, without retraining variability or causal attribution of temporal changes.
- **Chronological distribution shift:** test users, target counts, item availability and preferences can differ from validation; changes cannot automatically be ascribed to any single factor.
- **Original historical snapshot:** the intentionally stale user profiles and item catalog should not be confused with what a periodically refreshed system might accomplish.
- **Exploratory subgroup differences:** cold-start and known-user contrasts are descriptive, with different cohort compositions.
- **One method per final dataset:** alternative rankers were not compared on test and must not be evaluated retrospectively as new final-test winners.
- **No commercial impact measurement:** the study provides no estimates of CTR lift, sales, retention or causal customer outcomes.

## Implications for ML design

**What the results support:** benchmark inexpensive ranking policies; validate retrieval recall and target eligibility before investing in complex rankers; disclose how often fallback dominates; separate offline statistical evidence from service-operational evidence; and examine the consequences of model/catalog staleness.

**What the results do not support:** a claim that a more complex model is always better, that RRF or Logistic Regression is globally optimal, that the observed validation gains transferred to a future online population, or that poor out-of-time performance can be fixed simply by changing the ranking model.

## Subsequent research — separate from the released benchmark

A future **independently specified** experiment could explore rolling training cutoffs, refreshed item catalogs, content-aware cold-start retrieval, consistent candidate-pool training and inference, calibrated ranker transfer, or better serving concurrency. Such experiments require **new validation and genuinely untouched later test data**. The already exposed test must not be re-used to claim a new unbiased final result.

For the actual service behavior, see [serving robustness and HTTP load results](../serving/README.md). For the frozen evidence and traceability, consult [`final_results.json`](final_results.json), [`selection.lock.json`](selection.lock.json), [`test_attempt.json`](test_attempt.json) and the [immutable Baseline v1 reference](../baselines/v1/README.md).
