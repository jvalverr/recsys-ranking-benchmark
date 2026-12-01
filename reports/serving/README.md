# Stage 08 - Production-oriented inference

The project exposes **real, on-demand Top-K recommendations** through a FastAPI service. It loads the Stage 04 retrieval indexes and Stage 05 fitted ranking models, accesses a frozen historical user profile, generates candidates, and returns a freshly scored ranking. It does not replay saved validation predictions.

The service uses **training-cutoff snapshots**. It is an executable inference system, not a continuously updating recommendation platform. Validation targets and final-test labels are never packaged for serving.

## Architecture

```mermaid
flowchart LR
    A[HTTP request] --> B[SQLite history]
    B --> C[Popularity + kNN]
    C --> D[RRF candidates]
    D --> E[19 historical features]
    E --> F[Selected ranker]
    F --> G[Top-K response]
```

The non-learned RRF method uses the retrieval ordering directly. Logistic Regression, LightGBM Classifier, and LambdaMART apply the same 19-feature schema and column order used in Stage 05. Unknown users and users without useful collaborative history receive a popularity-based fallback.

## Verified implementation

The local implementation has passed the complete automated suite on **macOS / Python 3.13.2**:

| Verification | Observed result |
|:---|:---|
| Complete repository test suite | **62 passed, 10 warnings**, in 1.65 s |
| Serving unit and HTTP tests | **9 passed** |
| Serving integration test | **Passed:** snapshot feature parity with Stage 05 |
| Bundle generation | Completed for all three datasets |
| Bundle integrity | **10 artifacts verified** per dataset |
| API startup | Successful; three datasets loaded |
| OpenAPI / Swagger UI | Accessible at `http://127.0.0.1:8000/docs` |
| HTTP recommendation | Successful with the real MovieLens bundle |
| Docker deployment | Not yet verified in these executions |

The warnings originate from Pydantic v1's compatibility path under Python 3.13 and a Starlette TestClient / `httpx` deprecation. They did not cause test failures, but should be tracked as dependency-maintenance items.

![Swagger UI exposing the four API endpoints](figures/swagger-ui.png)

*The locally running OpenAPI interface documents the request schema and the four service endpoints.*

### Training-time serving snapshots

The offline packaging script created the following frozen bundles:

| Dataset | Historical cutoff (UTC) | Users | User-item pairs | Items with positive recency | Verified files |
|:---|:---|---:|---:|---:|---:|
| MovieLens 1M | `2000-11-22T03:06:26+00:00` | 4,870 | 700,144 | 3,444 | 10 |
| RetailRocket | `2015-08-02T23:30:55.147000+00:00` | 978,921 | 1,496,559 | 200,975 | 10 |
| Amazon Video Games | `2018-08-21T20:12:10.484000+00:00` | 79,333 | 570,210 | 17,974 | 10 |

The user counts reflect **historical users before each cutoff**, not the total users in each source dataset. User-item pair counts refer to the indexed, deduplicated snapshot representation, not raw event counts. Positive-item recency is derived from the retained training partition.

The builder validates Stage 03-05 provenance and writes `bundle.json`, `snapshot.sqlite`, `index/`, and `ranking/` under `artifacts/serving/<dataset>/`. Bundles contain user histories and must remain outside public Git repositories and Docker images.

## HTTP API

| Endpoint | Behavior |
|:---|:---|
| `GET /health` | Readiness and loaded dataset count |
| `GET /models` | Loaded datasets, cutoffs, ranking methods and defaults |
| `POST /recommend` | Compute candidate retrieval and optional learned reranking |
| `GET /metrics` | Process-local request, error, fallback and latency aggregates |

The application started successfully with Uvicorn and returned:

```json
{
  "status": "ready",
  "datasets_loaded": 3,
  "snapshot_serving": true,
  "updating_live": false
}
```

The root path (`/`) and `/favicon.ico` are not defined; HTTP 404 responses for those two paths are expected. API documentation is available at `/docs` and `/openapi.json`.

### Reproduce a recommendation

Start the API from the repository root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Request a supervised recommendation:

```bash
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{
    "dataset": "movielens-1m",
    "user_id": "1",
    "top_k": 10,
    "model": "logistic"
  }' | python -m json.tool
```

The observed request returned **10 unique ranked MovieLens items**, generated from **100 retrieved candidates**. The response included scores from the fitted Logistic Regression model, retrieval positions, and source attribution. Its leading item was `2858`, with a classifier score of approximately `0.8154`.

**Important interpretation:** user `"1"` returned `user_known: false`, `historical_items: 0`, and `fallback_reason: "unknown_user"`. This means that, at the **frozen training cutoff**, the identifier does not have a profile in the serving snapshot. It does **not** demonstrate personalized inference for this user. The supervised ranker was applied to popularity-fallback candidates; a separate known-user run is needed to demonstrate history-based personalization.

The configured candidate budget is an upper bound. Although `candidate_budget = 200`, this request returned `candidate_count = 100`, reflecting the candidates actually produced by the saved retrieval configuration. Increasing the serving limit alone does not guarantee a deeper retrieval pool.

### Demonstrate a user with historical interactions

To select a genuine historical MovieLens user with at least five positive items, query the serving snapshot without changing it:

```bash
python - <<'PY'
from pathlib import Path
import sqlite3

path = Path('artifacts/serving/movielens-1m/snapshot.sqlite').resolve()
with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as con:
    user = con.execute('''
        SELECT user_id, COUNT(*) AS total_items, SUM(positive) AS positive_items
        FROM user_items
        GROUP BY user_id
        HAVING SUM(positive) >= 5
        ORDER BY positive_items DESC, total_items DESC, user_id
        LIMIT 1
    ''').fetchone()
print(user)
PY
```

Use the returned identifier in `POST /recommend` or the smoke test:

```bash
python -m scripts.smoke_serving \
  --dataset movielens-1m \
  --user-id '<KNOWN_USER_ID>' \
  --model logistic \
  --top-k 10
```

Check `user_known: true`, a positive historical-item count and the number of `known_collaborative_seeds`. This distinguishes history-aware retrieval from popularity fallback. A known user may still need a fallback when their positive items are absent from the fitted collaborative catalog.

## Observed smoke-test behavior

Two real-bundle smoke tests succeeded:

| Scenario | Method | User history | Returned items | In-process total |
|:---|:---|:---|---:|---:|
| Explicit unknown user | RRF | Popularity fallback | 5 | 0.4378 ms |
| User `"1"`, absent at cutoff | Logistic Regression | Popularity fallback + supervised scoring | 10 | 4.5654 ms |

The first test generated candidates with `retrieval: 0.0922 ms`; no feature construction or learned scoring was needed. The second reported `retrieval: 0.0980 ms`, `features: 2.4505 ms`, and `scoring: 1.6630 ms`.

A separate HTTP `POST /recommend` for the Logistic Regression request also succeeded, reporting `in_process_total: 7.7412 ms` (retrieval 0.2708 ms, feature construction 4.0104 ms, scoring 2.1525 ms). Its subsequent `/metrics` response recorded one successful request, zero errors and one fallback.

**These are individual observations, not performance benchmarks.** The in-process timings exclude HTTP/network overhead; process-local counters reset when a new server or TestClient instance starts. A reliable P50/P95 or throughput claim requires repeated requests and a separate load-test protocol.

## Run and verify

The project uses the existing consolidated `requirements.txt`; a separate `requirements-serving-test.txt` is **not required** by the tested local installation.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check

python -m pytest tests/test_serving.py tests/test_serving_integration.py -v
python -m pytest tests/ -v
```

Create or recreate the three frozen serving bundles:

```bash
python -m scripts.build_serving_bundle --dataset movielens-1m
python -m scripts.build_serving_bundle --dataset retailrocket
python -m scripts.build_serving_bundle --dataset amazon-video-games
```

The builder rejects accidental overwrites unless `--overwrite` is supplied. Start Uvicorn as above and inspect `http://127.0.0.1:8000/docs`.

For local monitoring:

```bash
curl -s http://127.0.0.1:8000/metrics | python -m json.tool
```




## Docker deployment and verification

The FastAPI recommendation service is containerized with Docker Compose. The application runs using Python 3.12 and pinned serving dependencies, while the fitted model artifacts were originally generated in the Python 3.13.2 development environment.

### Verified container startup

The following operations have completed successfully:

| Verification | Result |
|:---|:---|
| Docker image build | Completed |
| Docker Compose service | Running |
| Uvicorn startup | Completed |
| Application readiness | Ready |
| Loaded datasets | 3 |
| HTTP port mapping | `127.0.0.1:8000 → 8000/tcp` |
| `GET /health` | HTTP 200 |

The observed readiness response is:

`{"status":"ready","datasets_loaded":3,"snapshot_serving":true,"updating_live":false}`

All three model bundles are loaded during application startup. The serving registry verifies bundle integrity and the model-library compatibility requirements before exposing the inference engines.

### Functional verification

The repository includes `scripts/verify_docker.py`, an automated test of the running Docker service.

They verify the following behavior:

1. The recommendation service is running as a Docker Compose container and responds to an internal HTTP readiness request.
2. All three datasets expose usable recommendation models.
3. Unknown users receive valid popularity-based recommendations.
4. Logistic Regression generates scores using a persisted model.
5. A historical MovieLens user activates collaborative retrieval and supervised reranking.
6. Invalid requests are rejected, and operational counters reflect executed calls.

Users execute the test from the repository root with `python -m scripts.verify_docker`.



### Deployment characteristics

The deployment separates immutable model artifacts from application code. The serving bundles are mounted from the host at `/models` in read-only mode, preventing their inclusion in the Docker image.

The container filesystem is configured as read-only, with a temporary filesystem for runtime needs. The service runs as a non-privileged user and uses localhost-only port publishing.

The model registry validates the saved feature schema and artifact fingerprints at startup. The service uses frozen training-cutoff histories, excluding validation and final-test targets.

The deployment currently uses Python 3.12, while the training environment used Python 3.13.2. Although the container initializes successfully with the pinned model libraries, inference compatibility must be confirmed using actual supervised predictions.

Operational metrics describe process-local, in-process recommendation execution. They do not represent network-level latency, sustained throughput, or production load-test results.

Public deployment would additionally require authentication policy enforcement, TLS, rate limiting, external monitoring, privacy review, and validated model-release procedures.



### Containerized Inference Validation

The recommendation service has been validated through Docker Compose using the three frozen dataset-specific serving bundles.

The functional verification exercises real HTTP inference through the running container and confirms:

- Successful container startup and application readiness.
- Model availability across all three datasets.
- Popularity-based fallback for unknown users.
- Collaborative retrieval for users with historical interactions.
- Supervised ranking using persisted estimators.
- Input validation and operational monitoring.

The automated functional smoke test completed successfully:

**DOCKER INFERENCE SMOKE TEST**

A separate numerical parity test compares the Docker API against the local inference engine using identical historical snapshots, retrieval indexes, and ranking models.

They evaluate 24 combinations across three datasets, four ranking methods, and two user scenarios. The validation checks candidate identity, ranking positions, retrieval provenance, historical-profile diagnostics, and numerical score consistency.

Users reproduce the tests with:

```bash
python -m scripts.verify_docker
python -m scripts.verify_docker_parity
```

The parity test produces an aggregate verification report at `reports/serving/docker_inference_parity.json`, without disclosing user identifiers or interaction histories.

The deployment uses Python 3.12 inside Docker and Python 3.13.2 in the original development environment. Passing numerical parity provides empirical compatibility evidence for the tested model artifacts and requests; it does not guarantee general compatibility across arbitrary package or interpreter versions.

The validation demonstrates functional model serving, not sustained-load capacity or production-grade availability.





## Docker end-to-end performance and robustness

The service can be evaluated using the already-tested Docker Compose deployment. The workload contains frozen-snapshot historical users and synthetic unknown users; it never consults validation or held-out test targets.

They measure client-observed **localhost HTTP round-trip P50/P95/P99**, successful requests per second, HTTP/model failures, fallback frequency, and sampled container memory usage under concurrency levels 1, 4 and 8. The service's own `in_process_total` timings are reported separately.

```bash
python -m scripts.verify_serving_robustness
python -m scripts.benchmark_serving --requests-per-dataset 200 --concurrency 1,4,8 --cold-fraction 0.25
python -m scripts.plot_stage09
```

Generated evidence:

- `reports/serving/robustness.json` — cold start, known-user inference, repeatability, invalid-input handling, and health after errors.
- `reports/serving/load_test.json` — numerical load measurements, workload details, and memory sampling scope.
- `reports/serving/load_test.md` — aggregate performance table.

HTTP timings include the local client, transport and JSON processing. The Python `urllib` client does not guarantee connection reuse, so these are not pure inference latency measurements. Memory uses sampled Docker cgroup consumption (including cache), not just Python RSS. No latency or throughput value is claimed until these scripts have run against the real container.




# Stage 09 integration

## Files

Copy `src/recsys/final_protocol.py`, `scripts/final_evaluation.py`, `scripts/benchmark_serving.py`, `scripts/verify_serving_robustness.py`, `scripts/plot_stage09.py`, `configs/final_evaluation.toml`, two `tests/test_*.py`, and `reports/final/README.md` to the matching paths of the existing repository. Append `reports/serving/STAGE09_ADDITION.md` to `reports/serving/README.md`; append `MAIN_README_ADDITION.md` to the main README. Never replace the existing Stage 03–08 code or serving bundles.

## Validation-only steps (safe before test release)

```bash
python -m pytest tests/test_final_protocol.py tests/test_load_testing.py -v
python -m pytest tests/ -v
python -m scripts.final_evaluation select
python -m scripts.final_evaluation preflight
python -m scripts.verify_serving_robustness
python -m scripts.benchmark_serving --requests-per-dataset 200 --concurrency 1,4,8
python -m scripts.plot_stage09
```

`select` writes a new exclusive `reports/final/selection.lock.json`, with a fixed cohort size and model choices. If selection is missing a validation report or finds a stale bundle, it fails rather than substituting a new model. `preflight` checks saved fingerprints and bundle loading, but not test labels.

An optional cost comparison runs all four ranking methods without using held-out labels:

```bash
python -m scripts.benchmark_serving --models all --requests-per-dataset 200 --concurrency 1,4,8
```

## Required frozen-release commit

```bash
git add configs/final_evaluation.toml src/recsys/final_protocol.py scripts/final_evaluation.py reports/final/selection.lock.json reports/final/validation_selection.md
git commit -m "Freeze Stage 09 validation-only final selection"
git tag final-selection-v1
```

If changing evaluation code, regenerate and *review* the lock **before** granting access to the final test. Do not overwrite a frozen selection already used to read test labels.

## One-time final evaluation (explicitly authorized)

Only after the above checks and full review:

```bash
python -m scripts.final_evaluation release --authorize I_AUTHORIZE_ONE_TIME_FINAL_TEST
```

After a successful release, regenerate presentation graphics and Markdown **without** reopening test labels:

```bash
python -m scripts.final_evaluation render
python -m scripts.plot_stage09
```

Do not use `release` to debug an untested implementation. Its exclusive attempt receipt cannot be overwritten; a failed authorized attempt must be treated as exposed test data. No test score may be used to tune or select an alternative configuration.

## Outputs

- `reports/final/selection.lock.json`: validation-only model selection, code and artifact hashes.
- `reports/final/validation_selection.md`: documented validation selection rationale.
- `reports/final/test_attempt.json`: irreversible authorization record.
- `reports/final/final_results.json` and `reports/final/README.md`: released aggregate test evidence.
- `data/processed/<dataset>/final_test/per_user_metrics.parquet`: private per-user diagnostics (do not commit).
- `reports/serving/load_test.json`, `load_test.md`, and `robustness.json`: end-to-end HTTP and robustness measurements from the Docker service.

Final evaluation intentionally retains the original training cutoff even when scoring test-period outcomes. There is no train+validation refit in this protocol. HTTP load tests never access final-test labels.






## Verified Docker inference and Stage 09 operational evaluation

### Container deployment: verified

The Docker Compose deployment has successfully built and started the `recsys-api` container, using a **Python 3.12** runtime with pinned model-serving dependencies. The application binds to `127.0.0.1:8000`, loads the three frozen dataset bundles and returns HTTP 200 from `/health`:

```json
{"status":"ready","datasets_loaded":3,"snapshot_serving":true,"updating_live":false}
```

The container's **functional inference smoke test passed**, including container-internal readiness, model discovery, cold-start recommendations on all three datasets, persisted Logistic Regression scoring, retrieval contributions from historical users, invalid-request handling (HTTP 422), and process-local monitoring:

```text
DOCKER INFERENCE SMOKE TEST: PASSED
```

A separate **local-versus-Docker inference parity check** was also reported successful. This verifies the tested recommendation outputs across the two Python runtimes; it does not guarantee model-artifact compatibility after future dependency upgrades. The service remains frozen-snapshot inference rather than live or continuously updating recommendation serving.

### Stage 09: HTTP latency, throughput, memory and robustness

The Stage 06 P95 latency measured only the candidate reranking path. Stage 09 separately benchmarks the **complete localhost HTTP request**, including transport, request processing, feature generation, scoring, and JSON serialization. The Python HTTP client may establish new connections between requests; results are therefore local workload measurements, not internet-facing service-level objectives.

The operational tests use only **training-cutoff SQLite user profiles** and synthetic nonexistent users. They do not read held-out validation or final-test target labels.

```bash
# Run from the repository root while Docker Compose is up.
docker compose ps
python -m scripts.verify_serving_robustness

# Optional short pilot before the definitive measurement.
python -m scripts.benchmark_serving --requests-per-dataset 30 --concurrency 1,4 --warmup 3

# Measurement intended for reporting.
python -m scripts.benchmark_serving --requests-per-dataset 200 --concurrency 1,4,8 --cold-fraction 0.25

# Plot the actual aggregate results.
python -m scripts.plot_final_evaluation
```

The benchmark reports P50/P95/P99 observed HTTP latency, successful requests per second, HTTP/model error rate, in-process timing, separate cold/historical-user P95 and fallback rates, and sampled Docker cgroup memory consumption (including cache). Memory peaks between samples may not be observed. Throughput depends on concurrency and on the specified cold-start workload mix.

**Machine-readable, aggregate evidence:**

- [`robustness.json`](robustness.json) — emitted only after the robustness checks succeed.
- [`load_test.json`](load_test.json) — actual load-test measurements and workload settings.
- [`load_test.md`](load_test.md) — aggregate results table.
- `figures/<dataset>_http_p95.svg` — P95 plots, generated from measured data.

The presence of the scripts does not by itself establish the numerical results. Report latency, throughput and memory values only after running and reviewing the measured outputs. They are distinct from the one-time final-test recommendation-quality evaluation documented in [`../final/PROTOCOL.md`](../final/PROTOCOL.md).

### Remaining production limitations

The service remains localhost-bound and uses immutable historical snapshots. There is no live event ingestion, automatic retraining, distributed serving, external metrics backend, validated Internet-facing TLS/rate-limiting controls, or sustained production availability claim. The Docker and local runtimes differ in Python minor version; verified parity applies to the tested artifacts and scenarios.


[Back to the main project](../../README.md) | [Ranking benchmark](../benchmark/README.md) | [Retrieval optimization](../optimization/README.md)
