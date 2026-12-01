# Stage 09 — Final Hold-out Evaluation

The final-test procedure is **read-once**. Model selection and protocol locking use only the frozen Stage 06 **Baseline v1 validation** reports. The final-test targets remain unqueried until an explicit release authorization.

**Chosen method (validation-only):** RRF for MovieLens 1M, RRF for RetailRocket, and Logistic Regression for Amazon Video Games, subject to the automated lock reproducing the validation report and provenance checks.

The final evaluation reuses the original Stage 03 training-cutoff histories, Stage 04 retrieval index, and Stage 05 ranking models. **It does not refit on validation.** The sample is an independent deterministic sample of up to 1,000 test users with observed-positive targets per dataset. Differences between validation and test are descriptive because the cohorts and evaluation windows differ.

## Controlled release

1. `python -m scripts.final_evaluation select` — validation-only selection; no access to test labels.
2. `python -m scripts.final_evaluation preflight` — checks all frozen code, configuration, bundles, and test file *existence* without reading labels.
3. `git add configs/final_evaluation.toml src/recsys/final_protocol.py scripts/final_evaluation.py reports/final/selection.lock.json reports/final/validation_selection.md && git commit -m "Lock final model selection" && git tag final-selection-v1`
4. **Only after independently reviewing the lock:** `python -m scripts.final_evaluation release --authorize I_AUTHORIZE_ONE_TIME_FINAL_TEST`.

Release writes `test_attempt.json` **before** opening test targets. Any subsequent release attempt is refused even if the first attempt fails. Investigate failures without modifying, rescoring or reselecting on the exposed test set. All three dataset results are computed with the preselected methods and then published as an aggregate `final_results.json`. Per-user evaluation data stay in gitignored `data/processed/<dataset>/final_test/`.

**Important:** Executing only `select` and `preflight` is safe before committing the selection. Do not run `release` until the deployment and evaluation logic have been reviewed and the locked configuration is final.

After a successful authorized release, they can regenerate aggregate presentation without reading test labels:

```bash
python -m scripts.final_evaluation render
python -m scripts.plot_stage09
```

The `README.md` in this directory is replaced with aggregate results only after a successful authorized release. It contains no fabricated pre-release test numbers.
