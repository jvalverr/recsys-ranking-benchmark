# Stage 07 — Retrieval Optimization & Ablation Studies

**Scope:** chronological validation · three real datasets · 1,000 positive-target users per retrieval/ablation experiment · 200 users per frozen-ranker sensitivity experiment.

This study extends the [frozen Stage 06 baseline](../baselines/v1/README.md) by evaluating larger candidate sets, retrieval diversification, implicit ALS, cold-start behavior, and retrained feature ablations. The objective is to identify **where relevant items are lost, whether reranking can exploit deeper retrieval, and whether quality gains justify their computational cost**.

The original baseline and final-test partitions remain unchanged. All comparisons in this report are **exploratory validation findings**, not final-test or confirmatory significance claims.

## 1. Executive findings

| Dataset | Candidate Recall v1 | Deep RRF @200 | Best Recall @1,000 | Best @1,000 retrieval strategy |
|:--|--:|--:|--:|:--|
| MovieLens 1M | 26.22% | 39.12% | **83.54%** | RRF + recency + ALS |
| RetailRocket | 3.19% | 4.44% | **12.52%** | RRF + ALS |
| Amazon Video Games | 8.52% | 10.12% | **25.55%** | RRF + recency + ALS |

The increase relative to Baseline v1 reflects **changed source-retrieval depth and candidate fusion as well as pool size**. In particular, *Deep RRF @200* is not necessarily identical to the original 200-candidate RRF configuration. It must not be interpreted as a controlled estimate of pool-size effects alone.

Three findings stand out. MovieLens benefits substantially from deeper candidate retrieval, but its popularity baseline captures nearly all of the best observed candidate recall at depth 1,000. RetailRocket remains dominated by missing positive user history. Amazon obtains greater ranking diversity from recency and ALS, but the additional inference cost is substantial.

## 2. Candidate retrieval and pool depth

The plots report **micro Candidate Recall**: retrieved observed-positive targets divided by all observed-positive targets in the same 1,000-user validation cohort. Within a given method, the sets for 100, 200, 500, and 1,000 candidates are nested prefixes of a single maximum-depth retrieval list.

### MovieLens 1M

![MovieLens candidate recall across retrieval sources and candidate budgets](figures/movielens-1m_candidate_recall.svg)

At 1,000 candidates, ordinary popularity obtains **83.21%** Candidate Recall, while RRF + recency + ALS reaches **83.54%**. The additional gain is **0.33 percentage points**. The sparse collaborative sources alone cover substantially fewer targets because they require positive historical seeds.

### RetailRocket

![RetailRocket candidate recall across retrieval sources and candidate budgets](figures/retailrocket_candidate_recall.svg)

At 1,000 candidates, Deep RRF reaches **12.00%**, and RRF + ALS reaches **12.52%**. These figures remain low despite target catalog coverage of 92.67% in Baseline v1. In the previous validation cohort, **929 of 1,000 users lacked retained training history**. Standalone ALS provides recommendations to only **5.2%** of the users in the current experiment. More sophisticated collaborative retrieval cannot replace a viable cold-user fallback.

### Amazon Video Games

![Amazon Video Games candidate recall across retrieval sources and candidate budgets](figures/amazon-video-games_candidate_recall.svg)

At 1,000 candidates, recent popularity alone reaches **25.38%** Candidate Recall; RRF + recency + ALS reaches **25.55%**, an increase of only **0.16 percentage points**. Deep RRF without recency or ALS reaches **21.55%**. The previously measured target catalog coverage of 61.61% also constrains what training-only retrieval can recover.

The increased candidate pool improves potential retrieval coverage, but **does not change NDCG@10 for an unchanged ranking whose first ten positions remain identical**. The next sections evaluate whether previously trained rankers can exploit deeper pools.

## 3. Ranking quality under deeper candidate pools

The following plots use **200 validation users per dataset** and the **unchanged Stage 05 ranking models**. These results are directly comparable across the four methods *within each 200-user experiment*, but not directly to the 1,000-user Stage 06 averages. Scoring up to 1,000 candidates also changes the candidate distribution relative to the rankers' original training conditions.

### MovieLens 1M

![MovieLens NDCG of frozen rankers across candidate budgets](figures/movielens-1m_ranking_depth.svg)

RRF remains ahead of the supervised rankers in this cohort: **0.3276 NDCG@10** compared with **0.3159** for Logistic Regression, **0.3114** for LightGBM, and approximately **0.3027** for LambdaMART. Increasing pool depth does not close the ranking gap.

### RetailRocket

![RetailRocket NDCG of frozen rankers across candidate budgets](figures/retailrocket_ranking_depth.svg)

RRF remains at **0.00715 NDCG@10**. The frozen LightGBM and LambdaMART models deteriorate as their candidate pools expand, with NDCG@10 reaching **0** at budgets 500 and 1,000 in this 200-user cohort. This is a warning about ranker transfer to a different candidate distribution, **not** evidence that larger pools are intrinsically harmful.

### Amazon Video Games

![Amazon NDCG of frozen rankers across candidate budgets](figures/amazon-video-games_ranking_depth.svg)

LightGBM produces the strongest ranking in this 200-user experiment, approximately **0.0212 NDCG@10** at 1,000 candidates, compared with **0.0132** for RRF. LambdaMART reaches **0.0211**. The differences are exploratory and do not replace the paired inference from Stage 06.

## 4. Feature ablations

Each ablation **re-trains the models** in the original inner chronological training fold after zeroing one feature group consistently in training and validation. The reported deltas are relative to a freshly trained **full-feature control**, not to the previously published Baseline v1 estimator. They represent descriptive sensitivity, not statistically confirmed feature importance.

### MovieLens 1M

![MovieLens changes in NDCG under retrained feature-group ablations](figures/movielens-1m_feature_ablation.svg)

LightGBM is particularly sensitive to the absence of retrieval features (**ΔNDCG = −0.01553**), followed by feature interactions (**−0.00739**) and user-history features (**−0.00672**). Logistic Regression is comparatively stable.

### RetailRocket

![RetailRocket changes in NDCG under retrained feature-group ablations](figures/retailrocket_feature_ablation.svg)

Only **106 informative training groups** are available in this experiment. Some deletions improve individual model scores, but their absolute magnitude and the limited number of informative groups make these results a basis for targeted investigation rather than feature elimination.

### Amazon Video Games

![Amazon changes in NDCG under retrained feature-group ablations](figures/amazon-video-games_feature_ablation.svg)

Removing retrieval features reduces Logistic Regression by **0.00198 NDCG@10**. Conversely, removing feature interactions improves Logistic Regression by **0.00168**, and removing user-history features improves LambdaMART by **0.00395**. These are model- and dataset-specific exploratory outcomes; they require paired intervals, seed sensitivity, and preferably a locked evaluation before any definitive feature-selection claim.

The training-group diagnostics and the LambdaMART hyperparameter grid are available in the generated [MovieLens](movielens-1m_validation.md), [RetailRocket](retailrocket_validation.md), and [Amazon](amazon-video-games_validation.md) reports.

## 5. Quality–cost trade-offs

The timing values below are the **P95 per-user generation time at the maximum configured retrieval-source depth**. They are repeated across candidate-budget rows by construction, so they **must not** be interpreted as independent latency measurements at 100, 200, 500, and 1,000 candidates. Times exclude full feature engineering, API/network overhead, and downstream ranking.

| Dataset | Deep RRF P95 | Best-recall fusion P95 | Cost ratio | Additional recall over Deep RRF @1,000 |
|:--|--:|--:|--:|--:|
| MovieLens 1M | 0.86 ms | 3.10 ms | ~3.6× | +0.24 pp |
| RetailRocket | 0.63 ms | 20.98 ms | ~33.3× | +0.52 pp |
| Amazon Video Games | 0.69 ms | 11.24 ms | ~16.3× | +4.00 pp |

The stronger quality–cost alternative for Amazon may be **recent popularity**: it provides 25.38% Candidate Recall with an observed full-depth P95 of approximately **0.07 ms**, close to the 25.55% recovery of the much more expensive four-source fusion. However, its initial NDCG@10 (**0.0099**) is lower than the fusion's (**0.0132**), so the final choice depends on the ranking-quality objective as well as retrieval coverage.

<details>
<summary><strong>View retrieval quality–cost plots for all datasets</strong></summary>

#### MovieLens 1M

![MovieLens retrieval NDCG versus full-depth generation cost](figures/movielens-1m_retrieval_cost.svg)

#### RetailRocket

![RetailRocket retrieval NDCG versus full-depth generation cost](figures/retailrocket_retrieval_cost.svg)

#### Amazon Video Games

![Amazon retrieval NDCG versus full-depth generation cost](figures/amazon-video-games_retrieval_cost.svg)

</details>

## 6. Reproducibility and verification

The complete automated suite passes on macOS with Python 3.13.2: **52 passed, 9 third-party Pydantic v1 deprecation warnings**. The Stage 07 retrieval, frozen-ranker and feature-ablation experiments were executed successfully on all three datasets; the optional ALS retrieval experiment was also executed on all three.

Plots are generated directly from the actual `summary.csv` files under `data/processed/<dataset>/optimization/`. The script prefers `retrieval_als/summary.csv` when available and falls back to `retrieval/summary.csv`; it does not re-train models or read final-test outcomes.

```bash
python -m scripts.plot_optimization
```

To regenerate one dataset only:

```bash
python -m scripts.plot_optimization --dataset amazon-video-games
```

The script writes GitHub-friendly SVG figures to `reports/optimization/figures/`. When the per-user paired-ablation intervals exist in `paired_deltas.csv`, the ablation plots include their actual confidence intervals; no intervals are synthesized when those values are absent.

The underlying aggregate experiment reports are available in the same directory:

- [MovieLens validation analysis](movielens-1m_validation.md)
- [RetailRocket validation analysis](retailrocket_validation.md)
- [Amazon Video Games validation analysis](amazon-video-games_validation.md)

### Interpretation boundaries

The experiments use the **validation cohort** and observed-positive targets. ALS is fitted on a resource-bounded subset of training interactions; its coverage and execution cost must be interpreted accordingly. Candidate recall comparisons are conditioned on the recorded retrieval configuration, including source depth, fusion policy, and seen-item exclusions.

Ranker transfer and ablations represent repeated exploratory model comparisons. The reported aggregate means do not establish confirmatory improvements without a predeclared paired statistical analysis and appropriate control for selection. The final-test partition remains untouched.

[Back to the main project](../../README.md) · [Frozen Baseline v1](../baselines/v1/README.md)
