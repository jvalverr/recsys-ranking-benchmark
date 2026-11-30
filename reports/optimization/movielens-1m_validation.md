# Stage 07 — movielens-1m (validation)

Exploratory sensitivity and ablation results; Baseline v1 is preserved separately.

All candidate rankings use fixed pre-validation history. No final-test data enter these analyses.

## Candidate-source and pool-size sensitivity

```text
           method  pool_size  users  candidate_recall_micro  candidate_recall_macro  ndcg_at_10  oracle_ndcg_at_10  user_coverage  mean_pool_size  full_depth_generation_p95_ms
              knn        100   1000                 0.05155                 0.11695     0.06260            0.23514          0.356          35.600                       0.32168
              knn        200   1000                 0.08038                 0.16618     0.06260            0.26920          0.356          71.029                       0.32168
              knn        500   1000                 0.12792                 0.24746     0.06260            0.31390          0.356         171.031                       0.32168
              knn       1000   1000                 0.15271                 0.28496     0.06260            0.33037          0.356         299.986                       0.32168
       popularity        100   1000                 0.24900                 0.29976     0.29591            0.79181          1.000         100.000                       0.11943
       popularity        200   1000                 0.38814                 0.44583     0.29591            0.86694          1.000         200.000                       0.11943
       popularity        500   1000                 0.63290                 0.67194     0.29591            0.93115          1.000         500.000                       0.11943
       popularity       1000   1000                 0.83211                 0.85277     0.29591            0.96972          1.000        1000.000                       0.11943
recent_popularity        100   1000                 0.24902                 0.29977     0.29591            0.79181          1.000         100.000                       0.09943
recent_popularity        200   1000                 0.38808                 0.44574     0.29591            0.86694          1.000         200.000                       0.09943
recent_popularity        500   1000                 0.63292                 0.67204     0.29591            0.93122          1.000         500.000                       0.09943
recent_popularity       1000   1000                 0.83180                 0.85247     0.29591            0.96972          1.000        1000.000                       0.09943
         rrf_deep        100   1000                 0.25151                 0.30965     0.29831            0.80411          1.000         100.000                       0.79663
         rrf_deep        200   1000                 0.39119                 0.46098     0.29831            0.88304          1.000         200.000                       0.79663
         rrf_deep        500   1000                 0.63581                 0.68825     0.29831            0.94300          1.000         500.000                       0.79663
         rrf_deep       1000   1000                 0.83303                 0.86337     0.29831            0.97740          1.000        1000.000                       0.79663
       rrf_recent        100   1000                 0.25104                 0.30546     0.29835            0.79876          1.000         100.000                       0.98838
       rrf_recent        200   1000                 0.39089                 0.45895     0.29835            0.88118          1.000         200.000                       0.98838
       rrf_recent        500   1000                 0.63567                 0.68603     0.29835            0.94171          1.000         500.000                       0.98838
       rrf_recent       1000   1000                 0.83294                 0.85855     0.29835            0.97372          1.000        1000.000                       0.98838
```

## Candidate sensitivity with optional ALS

```text
           method  pool_size  users  candidate_recall_micro  candidate_recall_macro  ndcg_at_10  oracle_ndcg_at_10  user_coverage  mean_pool_size  full_depth_generation_p95_ms
              als        100   1000                 0.04555                 0.11318     0.04776            0.22934          0.356          35.600                       1.93521
              als        200   1000                 0.07339                 0.16470     0.04776            0.26848          0.356          71.200                       1.93521
              als        500   1000                 0.12366                 0.23986     0.04776            0.30638          0.356         178.000                       1.93521
              als       1000   1000                 0.15827                 0.29277     0.04776            0.33306          0.356         356.000                       1.93521
              knn        100   1000                 0.05155                 0.11695     0.06260            0.23514          0.356          35.600                       0.36671
              knn        200   1000                 0.08038                 0.16618     0.06260            0.26920          0.356          71.029                       0.36671
              knn        500   1000                 0.12792                 0.24746     0.06260            0.31390          0.356         171.031                       0.36671
              knn       1000   1000                 0.15271                 0.28496     0.06260            0.33037          0.356         299.986                       0.36671
       popularity        100   1000                 0.24900                 0.29976     0.29591            0.79181          1.000         100.000                       0.12459
       popularity        200   1000                 0.38814                 0.44583     0.29591            0.86694          1.000         200.000                       0.12459
       popularity        500   1000                 0.63290                 0.67194     0.29591            0.93115          1.000         500.000                       0.12459
       popularity       1000   1000                 0.83211                 0.85277     0.29591            0.96972          1.000        1000.000                       0.12459
recent_popularity        100   1000                 0.24902                 0.29977     0.29591            0.79181          1.000         100.000                       0.10530
recent_popularity        200   1000                 0.38808                 0.44574     0.29591            0.86694          1.000         200.000                       0.10530
recent_popularity        500   1000                 0.63292                 0.67204     0.29591            0.93122          1.000         500.000                       0.10530
recent_popularity       1000   1000                 0.83180                 0.85247     0.29591            0.96972          1.000        1000.000                       0.10530
          rrf_als        100   1000                 0.25215                 0.32013     0.30000            0.81474          1.000         100.000                       2.92662
          rrf_als        200   1000                 0.39280                 0.46863     0.30000            0.88814          1.000         200.000                       2.92662
          rrf_als        500   1000                 0.63933                 0.69477     0.30000            0.94553          1.000         500.000                       2.92662
          rrf_als       1000   1000                 0.83455                 0.86603     0.30000            0.97832          1.000        1000.000                       2.92662
         rrf_deep        100   1000                 0.25151                 0.30965     0.29831            0.80411          1.000         100.000                       0.85877
         rrf_deep        200   1000                 0.39119                 0.46098     0.29831            0.88304          1.000         200.000                       0.85877
         rrf_deep        500   1000                 0.63581                 0.68825     0.29831            0.94300          1.000         500.000                       0.85877
         rrf_deep       1000   1000                 0.83303                 0.86337     0.29831            0.97740          1.000        1000.000                       0.85877
       rrf_recent        100   1000                 0.25104                 0.30546     0.29835            0.79876          1.000         100.000                       1.06172
       rrf_recent        200   1000                 0.39089                 0.45895     0.29835            0.88118          1.000         200.000                       1.06172
       rrf_recent        500   1000                 0.63567                 0.68603     0.29835            0.94171          1.000         500.000                       1.06172
       rrf_recent       1000   1000                 0.83294                 0.85855     0.29835            0.97372          1.000        1000.000                       1.06172
   rrf_recent_als        100   1000                 0.25196                 0.31668     0.30038            0.81159          1.000         100.000                       3.10426
   rrf_recent_als        200   1000                 0.39385                 0.46867     0.30038            0.88766          1.000         200.000                       3.10426
   rrf_recent_als        500   1000                 0.63944                 0.69263     0.30038            0.94396          1.000         500.000                       3.10426
   rrf_recent_als       1000   1000                 0.83540                 0.86612     0.30038            0.97790          1.000        1000.000                       3.10426
```

## Frozen-ranker depth sensitivity

```text
 pool_size              method  users  candidate_recall_macro  ndcg_at_10  recall_at_10  model_scoring_batch_ms  batch_candidate_rows
       100          lambdamart    200                 0.28545     0.30260       0.05961                16.68546                 20000
       100 lightgbm_classifier    200                 0.28545     0.31139       0.05943                16.36100                 20000
       100            logistic    200                 0.28545     0.31586       0.05994                 2.99979                 20000
       100                 rrf    200                 0.28545     0.32756       0.06300                     NaN                 20000
       200          lambdamart    200                 0.44037     0.30292       0.05933                32.28504                 40000
       200 lightgbm_classifier    200                 0.44037     0.31139       0.05943                27.64725                 40000
       200            logistic    200                 0.44037     0.31586       0.05994                 1.42204                 40000
       200                 rrf    200                 0.44037     0.32756       0.06300                     NaN                 40000
       500          lambdamart    200                 0.67516     0.30272       0.05944                74.14158                100000
       500 lightgbm_classifier    200                 0.67516     0.31139       0.05943                71.88196                100000
       500            logistic    200                 0.67516     0.31586       0.05994                 2.45992                100000
       500                 rrf    200                 0.67516     0.32756       0.06300                     NaN                100000
      1000          lambdamart    200                 0.85943     0.30272       0.05944               139.36967                200000
      1000 lightgbm_classifier    200                 0.85943     0.31139       0.05943               133.83879                200000
      1000            logistic    200                 0.85943     0.31586       0.05994                11.97129                200000
      1000                 rrf    200                 0.85943     0.32756       0.06300                     NaN                200000
```

## Retrained feature-group ablations

```text
                    ablation               model  ndcg_at_10  recall_at_10  train_seconds_all_three_models  informative_train_groups  delta_vs_refit_full
                all_features            logistic     0.29559       0.06086                         0.78344                      1130              0.00000
                all_features lightgbm_classifier     0.29343       0.06505                         0.78344                      1130              0.00000
                all_features          lambdamart     0.28589       0.06042                         0.78344                      1130              0.00000
        without_user_history            logistic     0.29544       0.06086                         0.71961                      1130             -0.00014
        without_user_history lightgbm_classifier     0.28672       0.05917                         0.71961                      1130             -0.00672
        without_user_history          lambdamart     0.28201       0.05826                         0.71961                      1130             -0.00388
        without_item_history            logistic     0.29558       0.06090                         0.76191                      1130             -0.00001
        without_item_history lightgbm_classifier     0.28951       0.06288                         0.76191                      1130             -0.00393
        without_item_history          lambdamart     0.28245       0.05813                         0.76191                      1130             -0.00344
   without_retrieval_signals            logistic     0.29735       0.06210                         0.69576                      1130              0.00177
   without_retrieval_signals lightgbm_classifier     0.27790       0.06377                         0.69576                      1130             -0.01553
   without_retrieval_signals          lambdamart     0.28530       0.06370                         0.69576                      1130             -0.00059
without_feature_interactions            logistic     0.29457       0.06055                         0.75400                      1130             -0.00101
without_feature_interactions lightgbm_classifier     0.28605       0.06340                         0.75400                      1130             -0.00739
without_feature_interactions          lambdamart     0.28553       0.05961                         0.75400                      1130             -0.00035
```

## LambdaMART hyperparameter sensitivity

```text
 num_leaves  min_child_samples  ndcg_at_10  delta_vs_full_refit  train_seconds  queries
          7                  5     0.29363              0.00775        0.28309     1000
          7                 10     0.29457              0.00868        0.28719     1000
          7                 30     0.29446              0.00857        0.28453     1000
         15                  5     0.28054             -0.00535        0.36780     1000
         15                 10     0.28589              0.00000        0.36830     1000
         15                 30     0.28793              0.00204        0.36798     1000
         31                  5     0.27687             -0.00901        0.52871     1000
         31                 10     0.28079             -0.00510        0.55301     1000
         31                 30     0.28406             -0.00182        0.54376     1000
```

## Interpretation guardrails

- Pool sizes are nested prefixes of rankings constructed with the same maximum source depth.
- Plain RRF NDCG@10 is expected to remain constant for budgets above K; oracle NDCG is a label-derived ceiling.
- Frozen-ranker deep-pool results can be out-of-distribution because the ranker was trained on smaller candidate sets.
- ALS, when enabled, is trained on a bounded subset and its catalog coverage is documented.
- Ablations are retrained using the original inner chronological fold.
- All comparisons are exploratory and do not establish superiority under repeated experiment selection.
- The final held-out test remains untouched.
