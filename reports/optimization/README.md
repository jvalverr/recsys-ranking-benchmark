# Stage 07 — Retrieval Optimization and Ablation Studies

This report collects **exploratory external-validation experiments** relative to the frozen [Baseline v1](../baselines/v1/README.md).

The experiments investigate four separate mechanisms:

1. **Candidate-pool sensitivity:** 100, 200, 500, and 1,000 candidates, built as nested prefixes of a single fixed-depth source ranking. Both Candidate Recall and the label-derived oracle NDCG ceiling are reported.
2. **Retrieval diversification:** Popularity, sparse Item–Item kNN, training-only recency-weighted popularity, RRF variants, and resource-bounded implicit ALS (optional).
3. **Cold-start diagnostics:** retrieval behavior among users with and without a positive pre-window history; item availability is measured relative to the frozen training catalog.
4. **Ranking sensitivity and ablations:** frozen Stage 05 rankers on deeper RRF pools; independent retraining after removal of each feature group; a small predeclared LambdaMART hyperparameter grid.

The reports are generated after the experiments run:

| Dataset | Exploratory validation report |
|:--|:--|
| MovieLens 1M | [Results](movielens-1m_validation.md) |
| RetailRocket | [Results](retailrocket_validation.md) |
| Amazon Video Games | [Results](amazon-video-games_validation.md) |

**Interpretation.** Enlarging a nested candidate pool can increase Candidate Recall, but an unchanged retrieval ordering does not necessarily improve RRF NDCG@10. The oracle NDCG ceiling quantifies an achievable maximum *if* an ideal reranker can identify recovered positive items. It is not an observed model result and must never be used as a predictive feature.

No final-test window is accessed. Exploratory comparisons involve multiple candidate strategies and ablations: bootstrap intervals do not by themselves establish statistically confirmed superiority after selection. Final-test evaluation is reserved until the selected configuration and protocol are frozen.

Source and generated artifacts are documented under `data/processed/<dataset>/optimization/`. User-level data remain local and are not committed.

[Back to project](../../README.md)
