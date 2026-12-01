# Final model selection — Validation-only decision

Selected before accessing any final-test target labels.

| Dataset | Chosen method | Validation NDCG@10 | Decision |
|:--|:--|--:|:--|
| movielens-1m | rrf | 0.298247 | no_supported_supervised_improvement_over_rrf |
| retailrocket | rrf | 0.004482 | no_supported_supervised_improvement_over_rrf |
| amazon-video-games | logistic | 0.013735 | positive_Holm_adjusted_paired_gain |

The candidates and all ranking models originate from the original
training cutoff. Models are **not refitted** using validation interactions.
Stage 07 ALS/recency variants remain exploratory and were not promoted.
The single final-test release evaluates one preselected method per dataset.

## Authorization sequence

1. Run `python -m scripts.final_evaluation select` once.
2. Run `python -m scripts.final_evaluation preflight` (no test labels read).
3. Commit the frozen selection and create Git tag `final-selection-v1`.
4. Explicitly authorize the one-time release command.

No final-test results exist in this document.
