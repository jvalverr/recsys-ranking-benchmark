# Stage 09 — Frozen final-evaluation protocol

## Purpose and current state

**Status: validation-only selection frozen; final test NOT YET RELEASED.**

- Complete automated suite on the development Mac: **74 passed, 10 dependency deprecation warnings, 0 failures**.
- Preflight: `PREFLIGHT PASSED: inputs frozen, three bundles valid; NO test labels read`.
- Selection: `movielens-1m → rrf`; `retailrocket → rrf`; `amazon-video-games → logistic`.
- Frozen Git tag: **`final-selection-v1`**, commit **`c93e45992ec93a002ad7a53a22a999d0edc207b5`**.
- The tag locks the evaluation implementation, protocol configuration, selection JSON, and validation decision report. Additional operational scripts and documentation can be committed separately **without moving the tag or changing locked inputs**.

## Validation-only model selection

| Dataset | Frozen method | Validation NDCG@10 | Selection rationale |
|:--|:--|--:|:--|
| MovieLens 1M | RRF | 0.298247 | No statistically supported supervised improvement against RRF |
| RetailRocket | RRF | 0.004482 | Supervised differences inconclusive |
| Amazon Video Games | Logistic Regression | 0.013735 | Positive paired improvement; Holm-adjusted p = 0.0054 |

Method selection is determined solely from the immutable Stage 06 Baseline v1 validation summaries. A ranker is eligible only if its paired NDCG@10 gain versus RRF is positive, the lower bootstrap confidence bound is above zero, and the Holm-adjusted p-value is below the protocol's alpha of 0.05. Exploratory Stage 07 retrieval changes are not adopted in the frozen baseline candidate-generation policy.

No model is refitted on validation interactions. All three datasets retain their existing Stage 03 training cutoffs, Stage 04 retrieval indexes, Stage 05 ranking artifacts, 19-feature contract and Stage 08 frozen historical snapshots. This is a deliberately conservative generalization experiment.

## Sampling and measurement contract

The primary ranking outcome is **NDCG@10**. Secondary outcomes include Recall@10, MAP@10, observed Precision@10, candidate recall, catalog-target coverage, user coverage, fallback rate and selected known-history/cold-start segments.

After explicit release authorization, the evaluation deterministically selects up to 1,000 users per dataset **with at least one observed-positive test target** using a fixed seed (`42`). Evaluation includes sampled users who receive zero candidates; such users contribute zero ranking quality. A user-level bootstrap with 2,000 repetitions estimates 95% confidence intervals, conditional on fixed fitted models and the selected test users.

Only the locked method is evaluated on the test set for each dataset. Validation and test evaluate distinct time windows and user cohorts; the reported **test minus validation** NDCG is descriptive, not a paired causal or statistical contrast. Observed positive interactions are incomplete relevance judgments; unobserved items are not assumed to be confirmed negatives. Results must not be used to reselect a new model and report a second final test.

## Reproducibility and immutable release

Run before release:

```bash
python -m pytest tests/ -v
python -m scripts.final_evaluation preflight
python -c 'from pathlib import Path; from scripts.final_evaluation import do_preflight; do_preflight(Path.cwd(), tagged=True); print("TAGGED PREFLIGHT PASSED")'
```

The **tagged preflight** additionally verifies that the current frozen selection file is byte-for-byte identical to the version in `final-selection-v1`. These checks do not read final-test target values.

After operational benchmarks and the final release-readiness review, **exactly one** release may be authorized:

```bash
python -m scripts.final_evaluation release --authorize I_AUTHORIZE_ONE_TIME_FINAL_TEST
```

The code creates `reports/final/test_attempt.json` exclusively **before the first final-test label query**. Even if the execution fails, it must be treated as a consumed test attempt: do not delete the receipt and rerun or tune the system using exposed targets. The runtime computes metrics for all three datasets before publishing aggregate results. Per-user results are private, local Parquet artifacts under `data/processed/<dataset>/final_test/` and must not be committed.

After a successful release, only the **published aggregates** are used for reporting:

```bash
python -m scripts.final_evaluation render
python -m scripts.plot_final_evaluation
```

`render` rewrites `reports/final/README.md` from `final_results.json` and **does not** reopen test labels. This `PROTOCOL.md` is intentionally kept separate, so the pre-registered methodology survives that rewrite.

## Outputs and disclosure

| Path | Status / purpose |
|:--|:--|
| `reports/final/selection.lock.json` | Frozen, versioned validation-only decision and hashes |
| `reports/final/validation_selection.md` | Frozen rationale from the validation summaries |
| `reports/final/test_attempt.json` | Created only at authorization; irreversible receipt |
| `reports/final/final_results.json` | Aggregate final metrics, available only after successful release |
| `reports/final/README.md` | Before release: status. After release: generated aggregate final report |
| `reports/final/figures/*_validation_vs_test.svg` | Generated only from published aggregates |
| `data/processed/<dataset>/final_test/per_user_metrics.parquet` | Private per-user diagnostics, excluded from version control |

Container benchmarks are independent of final-test labels. See [the serving report](../serving/README.md) and its aggregate operational results when available.
