# Docker HTTP load and robustness benchmark

A reproducible localhost benchmark of the **frozen Stage 08 service**.
It uses only training-cutoff SQLite histories; no test labels are accessed.

| Dataset | Model | Concurrency | Success | Error % | HTTP P50 (ms) | HTTP P95 (ms) | HTTP P99 (ms) | Throughput (req/s) | Sampled memory peak (MB) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| movielens-1m | rrf | 1 | 200/200 | 0.00% | 2.53 | 3.56 | 7.90 | 346.90 | 206.54 |
| movielens-1m | rrf | 4 | 200/200 | 0.00% | 11.76 | 17.11 | 19.24 | 370.67 | 210.01 |
| movielens-1m | rrf | 8 | 200/200 | 0.00% | 111.93 | 199.66 | 224.95 | 79.34 | 215.18 |
| retailrocket | rrf | 1 | 200/200 | 0.00% | 2.82 | 4.62 | 5.82 | 322.23 | 216.76 |
| retailrocket | rrf | 4 | 200/200 | 0.00% | 9.54 | 18.45 | 28.74 | 408.57 | 221.10 |
| retailrocket | rrf | 8 | 200/200 | 0.00% | 72.31 | 194.97 | 340.31 | 100.38 | 226.69 |
| amazon-video-games | logistic | 1 | 200/200 | 0.00% | 6.52 | 8.05 | 11.01 | 153.49 | 227.09 |
| amazon-video-games | logistic | 4 | 200/200 | 0.00% | 19.02 | 26.24 | 29.22 | 212.58 | 226.77 |
| amazon-video-games | logistic | 8 | 200/200 | 0.00% | 65.41 | 88.69 | 98.22 | 130.17 | 227.95 |

## Measurement contract

- Client HTTP latency is end-to-end for one localhost request, including HTTP and serialization.
- A Python `urllib` client is used; connection reuse is not guaranteed.
- P95/P99 describe the specified number of samples, not an availability SLA.
- Throughput is the number of successful requests divided by wall-clock elapsed time.
- Memory measurements sample container cgroup memory, including cache; peaks can be missed between samples.
- Cold-start and historical-user requests are mixed deterministically; fallback rates are workload-dependent.
- Load testing is separate from one-time final-test model evaluation; this benchmark never opens test labels.
- These localhost measurements must not be advertised as internet-facing production SLOs.

[Back to the serving report](README.md)
