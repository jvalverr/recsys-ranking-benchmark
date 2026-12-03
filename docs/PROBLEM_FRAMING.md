# Data Science Problem Framing

**Domain:** personalized recommendation · **Task:** Top-10 item ranking · **Evaluation:** chronological, offline, observed interactions

[Project overview](../README.md) · [Experimental design](EXPERIMENTS.md) · [Final results](../reports/final/README.md) · [Scientific interpretation](../reports/final/INTERPRETATION.md)

## The decision problem

A recommendation service must select a small, useful list of items from a much larger catalog using only the information available at the time of the request. In practice, this is **two related decisions**:

1. **Retrieval:** Which items deserve consideration? A reranker cannot recover a relevant item missing from its candidate pool.
2. **Ranking:** Among the retrieved items, which should appear in the first ten positions? Better models may be more expensive without delivering better rankings.

The benchmark asks:

> **Under what data conditions does supervised learning-to-rank justify its additional complexity over a strong, inexpensive retrieval-based ranking?**

The practical motivation is to avoid investing in sophisticated ranking models before establishing whether historical user profiles, catalog coverage, candidate quality, and inference cost are adequate. This is an **applied data science decision study**, not a claim of observed customer or commercial uplift.

## Intended users and decisions

| Audience | Question answered | Evidence supplied |
|:--|:--|:--|
| Data scientist | Is a supervised ranker meaningfully better than RRF? | Controlled candidate pools, paired validation comparisons, confidence intervals |
| ML engineer | Does the retrieval layer expose enough useful items to the ranker? | Candidate recall, frozen-catalog eligibility, fallback diagnostics |
| Technical lead | Is additional model complexity worth the operational cost? | Reranking, retrieval, and complete HTTP latency measured separately |
| Product stakeholder | Can this offline result justify a business claim? | Explicit limitations of observed-interaction labels and lack of online causal evaluation |

There is **no claimed deployment to real customers**. Conversion, revenue, click-through uplift, retention, and user satisfaction were **not measured**.

## Unit of analysis and prediction target

At a historical cutoff, the system receives a user identifier and returns an ordered list of up to ten item identifiers from a frozen candidate catalog. The evaluation asks whether the recommendations overlap with **future observed-positive interactions**.

The three datasets represent different feedback and sparsity regimes:

| Dataset | Source interactions | Positive-event policy | Main analytical challenge |
|:--|--:|:--|:--|
| [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) | 1,000,209 | Rating ≥ 4 on a five-point scale | Preference ranking with comparatively strong catalog overlap |
| [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) | 2,756,101 | Observed views, cart additions, and transactions in the default implicit task | Very sparse, short-lived user histories and cold start |
| [Amazon Reviews 2023 — Video Games](https://amazon-reviews-2023.github.io/main.html) | 814,586 | Rating ≥ 4 on a five-point scale | Time-varying catalog, delayed feedback, and item availability |

The counts total approximately **4.57 million source interactions**; the benchmark does not assume these feedback types have identical meaning. An unobserved interaction is **not** proof that the user dislikes an item. Amazon metadata exists but is not part of the predictive feature matrix in the frozen benchmark. The precise provenance of its 5-core filtering was not independently verified.

## Analytical questions

**Retrieval adequacy.** What fraction of future observed-positive items can be recovered from the original candidate pool? Do larger pools, recency-aware popularity, or implicit ALS materially improve that fraction?

**Ranking value.** When candidate sets are held fixed, do Logistic Regression, LightGBM Classifier, or LambdaMART improve NDCG@10 relative to Reciprocal Rank Fusion (RRF), with paired uncertainty accounted for?

**Generalization.** Does the selected model remain effective on a later, untouched temporal window without silently updating the user histories or item catalog?

**Population coverage.** What changes when a user is absent from the historical snapshot, or lacks positive collaborative seeds? Does fallback dominate the evaluated workload?

**Engineering feasibility.** Can the selected ranking policy serve real requests through a reproducible API, and what happens to end-to-end latency and throughput under concurrency?

These are **study questions and an explanatory framing**, not a claim that every question was preregistered before the initial experiments.

## Measurement framework

| Metric | What it answers | Key limitation |
|:--|:--|:--|
| **NDCG@10** (primary) | Are observed-positive items placed near the top? | Conditional on the observed labels and sampled users |
| Recall@10 / MAP@10 | How many relevant observed items are reached and how well are they ranked? | Missing interactions are not exhaustive relevance judgments |
| **Candidate Recall** | Do future positives enter retrieval at all? | A large candidate pool is not necessarily a good Top-10 ranking |
| **Catalog-target eligibility** | Are future positives even present in the historical model catalog? | Can decline as products enter the catalog after the cutoff |
| Fallback rate | How often does the system use a non-personalized or non-collaborative route? | Coverage of returned recommendations does not imply personalization |
| Latency and throughput | Is the deployed inference path operationally viable? | Localhost single-run tests do not establish service-level objectives |

The study reports *model quality*, *retrieval coverage*, and *service cost* separately; it avoids reducing all three to one composite score or unsupported business ROI.

## Research design and leakage controls

- Globally chronological partitions separate model fitting, validation, and final-test periods. Identical timestamps remain within the same partition.
- An additional chronological training split creates supervised candidate groups without using the external validation window for training.
- Retrieval indexes, feature statistics, and user-history profiles use information available before their relevant cutoff; user IDs, item IDs, and future labels are excluded from model features.
- The initial comparison places ranking methods on matched candidate sets within each dataset.
- Model selection uses frozen validation evidence. The selected configuration is tagged in Git, and an exclusive receipt is created **before** the authorized, single held-out evaluation.
- The final release retains the **original training-cutoff snapshot**: no refitting on validation and no intervening catalog or profile refresh.

This last choice deliberately tests a **stale-history deployment scenario**, not a recommender with continuously refreshed features. See the [locked protocol](../reports/final/protocol.md).

## What the observed evidence means

| Finding | Observed evidence | Decision implication |
|:--|:--|:--|
| Simpler ranking can be competitive | MovieLens RRF validation NDCG@10: **0.298247**; supervised methods did not establish a positive paired improvement | Use a strong simple baseline before increasing complexity |
| Supervised learning can help in some windows | Amazon Logistic Regression improved validation NDCG@10 by **29.8% relative to RRF** (Holm-adjusted p = 0.0054) | Promote only when validation supports the additional complexity |
| Temporal generalization may be poor | Amazon final-test NDCG@10 **0.004840**, versus **0.013735** on validation | Do not present a validation win as proof of future performance |
| Retrieval and catalog eligibility constrain rankers | Amazon test candidate recall **2.64%**; only **22.05%** of future positive targets in frozen catalog | Investigate candidate/catalog refresh in a **new** experimental protocol |
| Cold start can dominate the population | RetailRocket final-test fallback rate **95.10%** | Segment evaluation by historical availability; do not claim universal personalization |

The final-test results are **observations, not causal explanations**. No alternative ranking models were tested on the held-out window after selection, and none should be introduced retrospectively as a replacement winner.

## Scope, risks, and responsible interpretation

The offline sample includes users with at least one future observed-positive interaction, not the entire customer population. Confidence intervals reflect user sampling for the **fixed fitted models**, not repeated retraining, online traffic, or a validation-to-test significance test. Raw NDCG values should not be compared across datasets with different label semantics.

To establish online business value, a future deployment would require an appropriate exposure/logging policy, privacy and governance checks, business-aligned outcome metrics, and a properly designed online experiment. None of those outcomes is claimed here.

## Where the work continues

- [Experimental design and findings](EXPERIMENTS.md) — data preparation, algorithms, validation, sensitivity analyses.
- [Baseline v1](../reports/baselines/v1/README.md) — original frozen validation benchmark and artifact provenance.
- [Final results](../reports/final/README.md) — held-out metrics produced by the one-time release.
- [Scientific interpretation](../reports/final/INTERPRETATION.md) — temporal shift, cold start, alternative explanations and limitations.
- [Serving and Docker](../reports/serving/README.md) — evidence of inference execution and operational costs.
