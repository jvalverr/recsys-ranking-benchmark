# Stage 07 — retailrocket (validation)

Exploratory sensitivity and ablation results; Baseline v1 is preserved separately.

All candidate rankings use fixed pre-validation history. No final-test data enter these analyses.

## Candidate-source and pool-size sensitivity

```text
           method  pool_size  users  candidate_recall_micro  candidate_recall_macro  ndcg_at_10  oracle_ndcg_at_10  user_coverage  mean_pool_size  full_depth_generation_p95_ms
              knn        100   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.409                       0.26925
              knn        200   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.554                       0.26925
              knn        500   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.573                       0.26925
              knn       1000   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.573                       0.26925
       popularity        100   1000                 0.02444                 0.02113     0.00273            0.02281          1.000         100.000                       0.14595
       popularity        200   1000                 0.03704                 0.03276     0.00273            0.03507          1.000         200.000                       0.14595
       popularity        500   1000                 0.07333                 0.06820     0.00273            0.07210          1.000         500.000                       0.14595
       popularity       1000   1000                 0.11333                 0.10867     0.00273            0.11372          1.000        1000.000                       0.14595
recent_popularity        100   1000                 0.02519                 0.02130     0.00273            0.02300          1.000         100.000                       0.03505
recent_popularity        200   1000                 0.03704                 0.03276     0.00273            0.03507          1.000         200.000                       0.03505
recent_popularity        500   1000                 0.07333                 0.06820     0.00273            0.07210          1.000         500.000                       0.03505
recent_popularity       1000   1000                 0.11481                 0.11117     0.00273            0.11610          1.000        1000.000                       0.03505
         rrf_deep        100   1000                 0.03185                 0.02697     0.00448            0.02888          1.000         100.000                       0.54525
         rrf_deep        200   1000                 0.04444                 0.03859     0.00448            0.04114          1.000         200.000                       0.54525
         rrf_deep        500   1000                 0.08000                 0.07370     0.00448            0.07770          1.000         500.000                       0.54525
         rrf_deep       1000   1000                 0.12000                 0.11417     0.00448            0.11932          1.000        1000.000                       0.54525
       rrf_recent        100   1000                 0.03111                 0.02597     0.00273            0.02788          1.000         100.000                       0.71502
       rrf_recent        200   1000                 0.04444                 0.03859     0.00273            0.04114          1.000         200.000                       0.71502
       rrf_recent        500   1000                 0.08000                 0.07370     0.00273            0.07770          1.000         500.000                       0.71502
       rrf_recent       1000   1000                 0.11926                 0.11367     0.00273            0.11870          1.000        1000.000                       0.71502
```

## Candidate sensitivity with optional ALS

```text
           method  pool_size  users  candidate_recall_micro  candidate_recall_macro  ndcg_at_10  oracle_ndcg_at_10  user_coverage  mean_pool_size  full_depth_generation_p95_ms
              als        100   1000                 0.00741                 0.00800     0.00222            0.00823          0.052           5.200                      20.06265
              als        200   1000                 0.00963                 0.01033     0.00222            0.01053          0.052          10.400                      20.06265
              als        500   1000                 0.01185                 0.01078     0.00222            0.01126          0.052          26.000                      20.06265
              als       1000   1000                 0.01556                 0.01339     0.00222            0.01379          0.052          52.000                      20.06265
              knn        100   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.409                       0.34314
              knn        200   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.554                       0.34314
              knn        500   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.573                       0.34314
              knn       1000   1000                 0.00741                 0.00583     0.00264            0.00607          0.049           1.573                       0.34314
       popularity        100   1000                 0.02444                 0.02113     0.00273            0.02281          1.000         100.000                       0.15726
       popularity        200   1000                 0.03704                 0.03276     0.00273            0.03507          1.000         200.000                       0.15726
       popularity        500   1000                 0.07333                 0.06820     0.00273            0.07210          1.000         500.000                       0.15726
       popularity       1000   1000                 0.11333                 0.10867     0.00273            0.11372          1.000        1000.000                       0.15726
recent_popularity        100   1000                 0.02519                 0.02130     0.00273            0.02300          1.000         100.000                       0.04350
recent_popularity        200   1000                 0.03704                 0.03276     0.00273            0.03507          1.000         200.000                       0.04350
recent_popularity        500   1000                 0.07333                 0.06820     0.00273            0.07210          1.000         500.000                       0.04350
recent_popularity       1000   1000                 0.11481                 0.11117     0.00273            0.11610          1.000        1000.000                       0.04350
          rrf_als        100   1000                 0.03407                 0.02997     0.00478            0.03188          1.000         100.000                      20.97625
          rrf_als        200   1000                 0.04741                 0.04259     0.00478            0.04514          1.000         200.000                      20.97625
          rrf_als        500   1000                 0.08444                 0.07881     0.00478            0.08293          1.000         500.000                      20.97625
          rrf_als       1000   1000                 0.12519                 0.11951     0.00478            0.12466          1.000        1000.000                      20.97625
         rrf_deep        100   1000                 0.03185                 0.02697     0.00448            0.02888          1.000         100.000                       0.62964
         rrf_deep        200   1000                 0.04444                 0.03859     0.00448            0.04114          1.000         200.000                       0.62964
         rrf_deep        500   1000                 0.08000                 0.07370     0.00448            0.07770          1.000         500.000                       0.62964
         rrf_deep       1000   1000                 0.12000                 0.11417     0.00448            0.11932          1.000        1000.000                       0.62964
       rrf_recent        100   1000                 0.03111                 0.02597     0.00273            0.02788          1.000         100.000                       0.82130
       rrf_recent        200   1000                 0.04444                 0.03859     0.00273            0.04114          1.000         200.000                       0.82130
       rrf_recent        500   1000                 0.08000                 0.07370     0.00273            0.07770          1.000         500.000                       0.82130
       rrf_recent       1000   1000                 0.11926                 0.11367     0.00273            0.11870          1.000        1000.000                       0.82130
   rrf_recent_als        100   1000                 0.03185                 0.02763     0.00329            0.02965          1.000         100.000                      21.12080
   rrf_recent_als        200   1000                 0.04667                 0.04159     0.00329            0.04414          1.000         200.000                      21.12080
   rrf_recent_als        500   1000                 0.08370                 0.07870     0.00329            0.08270          1.000         500.000                      21.12080
   rrf_recent_als       1000   1000                 0.12296                 0.11867     0.00329            0.12370          1.000        1000.000                      21.12080
```

## Frozen-ranker depth sensitivity

```text
 pool_size              method  users  candidate_recall_macro  ndcg_at_10  recall_at_10  model_scoring_batch_ms  batch_candidate_rows
       100          lambdamart    200                  0.0175     0.00315        0.0050                20.48421                 20000
       100 lightgbm_classifier    200                  0.0175     0.00382        0.0075                27.68842                 20000
       100            logistic    200                  0.0175     0.00215        0.0050                 0.90954                 20000
       100                 rrf    200                  0.0175     0.00715        0.0100                     NaN                 20000
       200          lambdamart    200                  0.0375     0.00167        0.0050                38.42792                 40000
       200 lightgbm_classifier    200                  0.0375     0.00089        0.0025                49.92529                 40000
       200            logistic    200                  0.0375     0.00215        0.0050                 1.51012                 40000
       200                 rrf    200                  0.0375     0.00715        0.0100                     NaN                 40000
       500          lambdamart    200                  0.0675     0.00000        0.0000                86.26096                100000
       500 lightgbm_classifier    200                  0.0675     0.00000        0.0000               123.18350                100000
       500            logistic    200                  0.0675     0.00215        0.0050                 2.70921                100000
       500                 rrf    200                  0.0675     0.00715        0.0100                     NaN                100000
      1000          lambdamart    200                  0.0950     0.00000        0.0000               157.71800                200000
      1000 lightgbm_classifier    200                  0.0950     0.00000        0.0000               238.58221                200000
      1000            logistic    200                  0.0950     0.00215        0.0050                 6.10550                200000
      1000                 rrf    200                  0.0950     0.00715        0.0100                     NaN                200000
```

## Retrained feature-group ablations

```text
                    ablation               model  ndcg_at_10  recall_at_10  train_seconds_all_three_models  informative_train_groups  delta_vs_refit_full
                all_features            logistic     0.00330       0.00653                         0.36326                       106              0.00000
                all_features lightgbm_classifier     0.00467       0.00776                         0.36326                       106              0.00000
                all_features          lambdamart     0.00347       0.00550                         0.36326                       106              0.00000
        without_user_history            logistic     0.00269       0.00503                         0.33460                       106             -0.00060
        without_user_history lightgbm_classifier     0.00365       0.00687                         0.33460                       106             -0.00102
        without_user_history          lambdamart     0.00490       0.00726                         0.33460                       106              0.00144
        without_item_history            logistic     0.00516       0.00812                         0.32465                       106              0.00187
        without_item_history lightgbm_classifier     0.00369       0.00583                         0.32465                       106             -0.00098
        without_item_history          lambdamart     0.00362       0.00633                         0.32465                       106              0.00015
   without_retrieval_signals            logistic     0.00345       0.00627                         0.32013                       106              0.00015
   without_retrieval_signals lightgbm_classifier     0.00298       0.00546                         0.32013                       106             -0.00169
   without_retrieval_signals          lambdamart     0.00359       0.00750                         0.32013                       106              0.00012
without_feature_interactions            logistic     0.00353       0.00670                         0.33096                       106              0.00023
without_feature_interactions lightgbm_classifier     0.00421       0.00662                         0.33096                       106             -0.00046
without_feature_interactions          lambdamart     0.00299       0.00417                         0.33096                       106             -0.00048
```

## LambdaMART hyperparameter sensitivity

```text
 num_leaves  min_child_samples  ndcg_at_10  delta_vs_full_refit  train_seconds  queries
          7                  5     0.00360              0.00014        0.08923     1000
          7                 10     0.00360              0.00014        0.08890     1000
          7                 30     0.00452              0.00106        0.08902     1000
         15                  5     0.00384              0.00037        0.16188     1000
         15                 10     0.00347              0.00000        0.16215     1000
         15                 30     0.00355              0.00009        0.16348     1000
         31                  5     0.00339             -0.00008        0.30112     1000
         31                 10     0.00578              0.00231        0.30022     1000
         31                 30     0.00541              0.00194        0.29866     1000
```

## Interpretation guardrails

- Pool sizes are nested prefixes of rankings constructed with the same maximum source depth.
- Plain RRF NDCG@10 is expected to remain constant for budgets above K; oracle NDCG is a label-derived ceiling.
- Frozen-ranker deep-pool results can be out-of-distribution because the ranker was trained on smaller candidate sets.
- ALS, when enabled, is trained on a bounded subset and its catalog coverage is documented.
- Ablations are retrained using the original inner chronological fold.
- All comparisons are exploratory and do not establish superiority under repeated experiment selection.
- The final held-out test remains untouched.
