# Locked Model Selection and Held-Out Evaluation Protocol

**Status:** original selection frozen and **single final-test release completed**. This file preserves the **historical evaluation contract**; it is not a new invitation to run or revise the final experiment.

[Final results](README.md) · [Scientific interpretation](INTERPRETATION.md) · [Frozen baseline](../baselines/v1/README.md) · [Data science problem](../../docs/PROBLEM_FRAMING.md)

## Provenance and irreversible decision

| Item | Recorded value |
|:--|:--|
| Selection source | Frozen Baseline v1 **validation-only** aggregate summaries |
| Pre-release Git tag | **`final-selection-v1`** |
| Selection commit | `c93e45992ec93a002ad7a53a22a999d0edc207b5` |
| Final-test release | **2026-12-01 21:54:32 UTC** |
| Authorized attempts | **One completed release** |
| Selection record | [`selection.lock.json`](selection.lock.json) |
| Read-once receipt | [`test_attempt.json`](test_attempt.json) |
| Published aggregates | [`final_results.json`](final_results.json) |

The tagged selection was reviewed and verified **before the first authorized access to final-test labels**. Subsequent data interpretation did not create an opportunity to change models and re-run an unbiased final comparison. Preserve the original Git tag and source hashes.

## Validation-only selection rule

Four ranking policies were eligible in the original validation benchmark: RRF, Logistic Regression, LightGBM Classifier and LambdaMART. The system promotes a supervised policy over RRF **only when all three conditions hold**:

1. Positive mean paired improvement in NDCG@10.
2. Positive lower bound of the paired-bootstrap confidence interval.
3. Holm-adjusted sign-flip test p-value **below 0.05**.

If none qualify, choose RRF. The original validation comparisons each use **1,000 observed-positive users** and matched candidate pools. Retrieval-depth/ALS experiments were exploratory and **not eligible** for promotion into this original locked policy.

| Dataset | Frozen selection | Validation NDCG@10 | Decision basis |
|:--|:--|--:|:--|
| MovieLens 1M | **RRF** | 0.298247 | No supported positive supervised improvement |
| RetailRocket | **RRF** | 0.004482 | Supervised comparisons inconclusive |
| Amazon Video Games | **Logistic Regression** | 0.013735 | Supported positive paired improvement; adjusted p ≈ 0.0054 |

## Fitted artifacts and permitted history

The final test reused **exactly the original training-cutoff** retrieval indexes, supervised ranking artifacts, 19-feature contract and frozen historical user profiles. The final policy was **not** refitted with validation-period interactions. Item catalogs, recency statistics and profiles were **not** updated from validation history. The original candidate budget was checked against the locked serving bundle.

This conservatism isolates one well-defined deployment policy, although it also means the evaluation measures temporal staleness rather than a dynamically refreshed recommender.

The lock records configuration and SHA-256 digests of the protected inputs, including model bundle contents. The preflight validated these hashes and required the selection file to match its version under `final-selection-v1`. It checked the **existence** of test files without reading their labels.

## Sampling contract and metrics

**Selection of test users:** only after the exclusive release receipt existed, the script selected **up to 1,000 users per dataset** with at least one observed-positive test interaction, using a deterministic hash ordering seeded with **42**. Their distinct positive future items formed the observed-target sets. Users with no retrieved candidates still contributed **zero** to ranking-quality metrics.

**Primary metric:** NDCG@10. **Secondary metrics:** Recall@10, MAP@10, observed-hit Precision@10, Candidate Recall, eligible positive targets in the frozen catalog, candidate-bearing user coverage, fallback rate, and eligible known-history/unknown-user segments.

**Uncertainty:** a **2,000-repetition user bootstrap** computes 95% confidence intervals conditional on the sampled test users and fixed fitted models. The original validation benchmark used paired intervals, sign-flip tests and Holm correction for model selection; **test-vs-validation differences are descriptive**, with no paired cross-period significance asserted.

The selected test population differs from all possible future users: a lack of interaction does not prove dislike, and the evaluation is not an unbiased estimate of online CTR, purchases or product value.

## One-time authorization and publishing semantics

The original release command required an explicit literal authorization and performed a **tagged preflight**. Before reading any test outcome, it wrote `reports/final/test_attempt.json` using exclusive creation. If a run had failed after that point, the attempt would still have counted; deleting the receipt and retrying would have invalidated the one-time-release policy.

The release **completed** across all three datasets. It published aggregated results only after the three computations succeeded; individual test-user results remain local Parquet files under `data/processed/<dataset>/final_test/` and are excluded from Git.

**Do not execute the `release` command again. Do not remove or reset the attempt receipt. Do not reselect models using the observed final-test metrics.**

## Read-only reproducibility and reporting

The released aggregate outputs may be inspected or plotted without querying the original test labels:

```bash
python -m scripts.plot_final_evaluation
python -m pytest tests/ -q
```

`python -m scripts.final_evaluation render` is an **aggregate-only presentation regeneration** command, not a new evaluation. However, it overwrites `reports/final/README.md` with the generator's standard template and can remove curated explanatory material. The archived [scientific interpretation](INTERPRETATION.md) and this protocol are intentionally separate.

| Published resource | Function |
|:--|:--|
| [`selection.lock.json`](selection.lock.json) | Selected method, settings, protected SHA-256 inputs |
| [`validation_selection.md`](validation_selection.md) | Pre-release human-readable justification |
| [`test_attempt.json`](test_attempt.json) | One-attempt receipt with release provenance |
| [`final_results.json`](final_results.json) | Published aggregate outcomes and test-file fingerprints |
| [`README.md`](README.md) | Human-readable results overview |
| [`INTERPRETATION.md`](INTERPRETATION.md) | Scientific reading of outcomes and limitations |
| [`../baselines/v1/`](../baselines/v1/README.md) | Prior immutable validation evidence |

A subsequent model iteration is possible, but it must declare a **new independent protocol** and reserve a genuinely untouched evaluation window. The exposed test is no longer an unbiased model-selection resource.
