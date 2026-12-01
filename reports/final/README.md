# Final held-out evaluation

**Read-once release:** models, feature schema, retrieval index, user history
cutoff, sampling method and metric definition were locked before test access.

| Dataset | Selected model | Validation NDCG@10 | Test NDCG@10 | Test - Validation | Test 95% CI | Candidate Recall |
|:--|:--|--:|--:|--:|:--|--:|
| movielens-1m | rrf | 0.298247 | 0.243411 | -0.054836 | [0.227275, 0.259950] | 26.16% |
| retailrocket | rrf | 0.004482 | 0.005970 | +0.001488 | [0.002637, 0.010040] | 2.94% |
| amazon-video-games | logistic | 0.013735 | 0.004840 | -0.008895 | [0.002453, 0.007849] | 2.64% |

The difference between validation and test is a **descriptive**
generalization diagnostic. The cohorts contain independently sampled
positive-target users; no paired validation–test significance is claimed.

## Other test indicators

| Dataset | Users | Recall@10 | MAP@10 | Observed Precision@10 | Catalog target coverage | User coverage | Fallback rate |
|:--|--:|--:|--:|--:|--:|--:|--:|
| movielens-1m | 1000 | 0.056725 | 0.152423 | 0.227300 | 99.82% | 100.00% | 37.80% |
| retailrocket | 1000 | 0.011950 | 0.004018 | 0.001500 | 88.94% | 100.00% | 95.10% |
| amazon-video-games | 1000 | 0.006548 | 0.002539 | 0.002800 | 22.05% | 100.00% | 42.40% |

## Interpretation safeguards

- The same Stage 03 training-cutoff snapshot and Stage 05 models serve every test request.
- No validation-period history is added to the model or feature store.
- Users are sampled deterministically only after final-test release authorization.
- Observed-positive targets are incomplete relevance evidence; unobserved items are not confirmed negatives.
- The 95% bootstrap intervals condition on one fitted model and the sampled test users.
- Selection among alternatives is completed on validation. Only one method per dataset is tested.
- Per-user evaluation files remain private under `data/processed/`.
- This result must not be used to retune and report a second final test.

## Provenance

Frozen selection: [`selection.lock.json`](selection.lock.json), Git tag `final-selection-v1`.
Aggregate machine-readable results: [`final_results.json`](final_results.json).
