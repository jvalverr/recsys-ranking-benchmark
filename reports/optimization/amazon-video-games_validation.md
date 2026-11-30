# Stage 07 — amazon-video-games (validation)

Exploratory sensitivity and ablation results; Baseline v1 is preserved separately.

All candidate rankings use fixed pre-validation history. No final-test data enter these analyses.

## Candidate-source and pool-size sensitivity

```text
           method  pool_size  users  candidate_recall_micro  candidate_recall_macro  ndcg_at_10  oracle_ndcg_at_10  user_coverage  mean_pool_size  full_depth_generation_p95_ms
              knn        100   1000                 0.03669                 0.04200     0.00827            0.05087          0.687          58.275                       0.16812
              knn        200   1000                 0.04553                 0.05099     0.00827            0.06122          0.687          95.654                       0.16812
              knn        500   1000                 0.05175                 0.05779     0.00827            0.06836          0.687         131.380                       0.16812
              knn       1000   1000                 0.05372                 0.06035     0.00827            0.07100          0.687         140.582                       0.16812
       popularity        100   1000                 0.06125                 0.05714     0.00908            0.07665          1.000         100.000                       0.10821
       popularity        200   1000                 0.08385                 0.07195     0.00908            0.09541          1.000         200.000                       0.10821
       popularity        500   1000                 0.14674                 0.12579     0.00908            0.16070          1.000         500.000                       0.10821
       popularity       1000   1000                 0.20079                 0.17012     0.00908            0.21180          1.000        1000.000                       0.10821
recent_popularity        100   1000                 0.06944                 0.06483     0.00990            0.08548          1.000         100.000                       0.04888
recent_popularity        200   1000                 0.10187                 0.09098     0.00990            0.11810          1.000         200.000                       0.04888
recent_popularity        500   1000                 0.17065                 0.15277     0.00990            0.19180          1.000         500.000                       0.04888
recent_popularity       1000   1000                 0.25385                 0.23084     0.00990            0.27839          1.000        1000.000                       0.04888
         rrf_deep        100   1000                 0.07501                 0.07027     0.01095            0.09191          1.000         100.000                       0.55814
         rrf_deep        200   1000                 0.10121                 0.09096     0.01095            0.11709          1.000         200.000                       0.55814
         rrf_deep        500   1000                 0.15821                 0.13555     0.01095            0.17145          1.000         500.000                       0.55814
         rrf_deep       1000   1000                 0.21553                 0.18255     0.01095            0.22535          1.000        1000.000                       0.55814
       rrf_recent        100   1000                 0.07992                 0.07544     0.01300            0.09784          1.000         100.000                       0.77359
       rrf_recent        200   1000                 0.10842                 0.09867     0.01300            0.12670          1.000         200.000                       0.77359
       rrf_recent        500   1000                 0.17294                 0.15059     0.01300            0.18891          1.000         500.000                       0.77359
       rrf_recent       1000   1000                 0.24009                 0.20816     0.01300            0.25296          1.000        1000.000                       0.77359
```

## Candidate sensitivity with optional ALS

```text
           method  pool_size  users  candidate_recall_micro  candidate_recall_macro  ndcg_at_10  oracle_ndcg_at_10  user_coverage  mean_pool_size  full_depth_generation_p95_ms
              als        100   1000                 0.04618                 0.05293     0.01042            0.06300          0.701          70.100                      10.20255
              als        200   1000                 0.06322                 0.07307     0.01042            0.08623          0.701         140.200                      10.20255
              als        500   1000                 0.09401                 0.10298     0.01042            0.12107          0.701         350.500                      10.20255
              als       1000   1000                 0.12709                 0.14143     0.01042            0.16368          0.701         701.000                      10.20255
              knn        100   1000                 0.03669                 0.04200     0.00827            0.05087          0.687          58.275                       0.32533
              knn        200   1000                 0.04553                 0.05099     0.00827            0.06122          0.687          95.654                       0.32533
              knn        500   1000                 0.05175                 0.05779     0.00827            0.06836          0.687         131.380                       0.32533
              knn       1000   1000                 0.05372                 0.06035     0.00827            0.07100          0.687         140.582                       0.32533
       popularity        100   1000                 0.06125                 0.05714     0.00908            0.07665          1.000         100.000                       0.11167
       popularity        200   1000                 0.08385                 0.07195     0.00908            0.09541          1.000         200.000                       0.11167
       popularity        500   1000                 0.14674                 0.12579     0.00908            0.16070          1.000         500.000                       0.11167
       popularity       1000   1000                 0.20079                 0.17012     0.00908            0.21180          1.000        1000.000                       0.11167
recent_popularity        100   1000                 0.06944                 0.06483     0.00990            0.08548          1.000         100.000                       0.07197
recent_popularity        200   1000                 0.10187                 0.09098     0.00990            0.11810          1.000         200.000                       0.07197
recent_popularity        500   1000                 0.17065                 0.15277     0.00990            0.19180          1.000         500.000                       0.07197
recent_popularity       1000   1000                 0.25385                 0.23084     0.00990            0.27839          1.000        1000.000                       0.07197
          rrf_als        100   1000                 0.07861                 0.07259     0.01353            0.09450          1.000         100.000                      11.02401
          rrf_als        200   1000                 0.11006                 0.10050     0.01353            0.12768          1.000         200.000                      11.02401
          rrf_als        500   1000                 0.17458                 0.15680     0.01353            0.19426          1.000         500.000                      11.02401
          rrf_als       1000   1000                 0.23813                 0.21138     0.01353            0.25664          1.000        1000.000                      11.02401
         rrf_deep        100   1000                 0.07501                 0.07027     0.01095            0.09191          1.000         100.000                       0.69170
         rrf_deep        200   1000                 0.10121                 0.09096     0.01095            0.11709          1.000         200.000                       0.69170
         rrf_deep        500   1000                 0.15821                 0.13555     0.01095            0.17145          1.000         500.000                       0.69170
         rrf_deep       1000   1000                 0.21553                 0.18255     0.01095            0.22535          1.000        1000.000                       0.69170
       rrf_recent        100   1000                 0.07992                 0.07544     0.01300            0.09784          1.000         100.000                       0.93029
       rrf_recent        200   1000                 0.10842                 0.09867     0.01300            0.12670          1.000         200.000                       0.93029
       rrf_recent        500   1000                 0.17294                 0.15059     0.01300            0.18891          1.000         500.000                       0.93029
       rrf_recent       1000   1000                 0.24009                 0.20816     0.01300            0.25296          1.000        1000.000                       0.93029
   rrf_recent_als        100   1000                 0.08090                 0.07612     0.01316            0.09899          1.000         100.000                      11.24431
   rrf_recent_als        200   1000                 0.11726                 0.10626     0.01316            0.13562          1.000         200.000                      11.24431
   rrf_recent_als        500   1000                 0.18506                 0.16578     0.01316            0.20512          1.000         500.000                      11.24431
   rrf_recent_als       1000   1000                 0.25549                 0.22618     0.01316            0.27320          1.000        1000.000                      11.24431
```

## Frozen-ranker depth sensitivity

```text
 pool_size              method  users  candidate_recall_macro  ndcg_at_10  recall_at_10  model_scoring_batch_ms  batch_candidate_rows
       100          lambdamart    200                 0.07016     0.02076       0.03226                16.69450                 20000
       100 lightgbm_classifier    200                 0.07016     0.02165       0.02832                18.44788                 20000
       100            logistic    200                 0.07016     0.01622       0.02256                 0.90900                 20000
       100                 rrf    200                 0.07016     0.01323       0.02418                     NaN                 20000
       200          lambdamart    200                 0.10236     0.02033       0.03164                30.59671                 40000
       200 lightgbm_classifier    200                 0.10236     0.02125       0.02776                36.38212                 40000
       200            logistic    200                 0.10236     0.01622       0.02256                 1.29858                 40000
       200                 rrf    200                 0.10236     0.01323       0.02418                     NaN                 40000
       500          lambdamart    200                 0.14805     0.02111       0.03264                68.77500                100000
       500 lightgbm_classifier    200                 0.14805     0.02122       0.02776                82.04450                100000
       500            logistic    200                 0.14805     0.01622       0.02256                 2.79879                100000
       500                 rrf    200                 0.14805     0.01323       0.02418                     NaN                100000
      1000          lambdamart    200                 0.18599     0.02106       0.03264               133.25317                200000
      1000 lightgbm_classifier    200                 0.18599     0.02122       0.02776               146.23646                200000
      1000            logistic    200                 0.18599     0.01622       0.02256                 6.14546                200000
      1000                 rrf    200                 0.18599     0.01323       0.02418                     NaN                200000
```

## Retrained feature-group ablations

```text
                    ablation               model  ndcg_at_10  recall_at_10  train_seconds_all_three_models  informative_train_groups  delta_vs_refit_full
                all_features            logistic     0.01374       0.02051                         0.59933                       373              0.00000
                all_features lightgbm_classifier     0.01214       0.02065                         0.59933                       373              0.00000
                all_features          lambdamart     0.01231       0.02069                         0.59933                       373              0.00000
        without_user_history            logistic     0.01454       0.02034                         0.54716                       373              0.00080
        without_user_history lightgbm_classifier     0.01125       0.01859                         0.54716                       373             -0.00090
        without_user_history          lambdamart     0.01626       0.02118                         0.54716                       373              0.00394
        without_item_history            logistic     0.01290       0.01881                         0.54150                       373             -0.00084
        without_item_history lightgbm_classifier     0.01204       0.01768                         0.54150                       373             -0.00010
        without_item_history          lambdamart     0.01274       0.01737                         0.54150                       373              0.00043
   without_retrieval_signals            logistic     0.01176       0.01721                         0.51710                       373             -0.00198
   without_retrieval_signals lightgbm_classifier     0.01092       0.01621                         0.51710                       373             -0.00123
   without_retrieval_signals          lambdamart     0.01234       0.02325                         0.51710                       373              0.00003
without_feature_interactions            logistic     0.01541       0.02125                         0.56566                       373              0.00168
without_feature_interactions lightgbm_classifier     0.01240       0.02194                         0.56566                       373              0.00026
without_feature_interactions          lambdamart     0.01485       0.02747                         0.56566                       373              0.00253
```

## LambdaMART hyperparameter sensitivity

```text
 num_leaves  min_child_samples  ndcg_at_10  delta_vs_full_refit  train_seconds  queries
          7                  5     0.01428              0.00197        0.18077     1000
          7                 10     0.01426              0.00194        0.18271     1000
          7                 30     0.01466              0.00235        0.18096     1000
         15                  5     0.01549              0.00318        0.25145     1000
         15                 10     0.01231              0.00000        0.26788     1000
         15                 30     0.01220             -0.00011        0.26632     1000
         31                  5     0.01477              0.00245        0.42400     1000
         31                 10     0.01236              0.00004        0.43019     1000
         31                 30     0.00901             -0.00330        0.42582     1000
```

## Interpretation guardrails

- Pool sizes are nested prefixes of rankings constructed with the same maximum source depth.
- Plain RRF NDCG@10 is expected to remain constant for budgets above K; oracle NDCG is a label-derived ceiling.
- Frozen-ranker deep-pool results can be out-of-distribution because the ranker was trained on smaller candidate sets.
- ALS, when enabled, is trained on a bounded subset and its catalog coverage is documented.
- Ablations are retrained using the original inner chronological fold.
- All comparisons are exploratory and do not establish superiority under repeated experiment selection.
- The final held-out test remains untouched.
