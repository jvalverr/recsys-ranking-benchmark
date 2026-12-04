# Local Deployment and API Usage

This is the **operational runbook** for the Dockerized recommendation service. It focuses on **starting, testing, inspecting and shutting down** the deployed application. For architectural evidence and measured performance, see the [serving report](../reports/serving/README.md).

[Overview](../README.md) · [Serving evidence](../reports/serving/README.md) · [Reproducibility](REPRODUCIBILITY.md) · [CI](CI_AND_TESTING.md) · [Demo](PORTFOLIO_DEMO.md)

## Prerequisites

- Python environment with the repository installed, Docker Desktop/Engine and Docker Compose.
- The project root contains `Dockerfile`, `compose.yaml`, `configs/serving.toml`, `requirements-serving-lock.txt` and `requirements.txt`.
- Locally built bundles exist under `artifacts/serving/` for **all three datasets**. They are not distributed with Git and contain frozen user histories.
- Port **8000** on localhost is available; stop any previous `uvicorn` process bound to it.

For a fresh clone without model artifacts, follow [reproducibility](REPRODUCIBILITY.md) to prepare the public data, train the models and generate each bundle. **The CI image-build job does not supply the private model artifacts.**

## Start the service

From the repository root:

```bash
docker compose config
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail=60
```

The service is published on **`127.0.0.1:8000`**, not a public network interface. After startup:

```bash
curl -sS http://127.0.0.1:8000/health | python -m json.tool
```

Expected response with all bundles present:

```json
{
  "status": "ready",
  "datasets_loaded": 3,
  "snapshot_serving": true,
  "updating_live": false
}
```

The response demonstrates *application readiness*, not an accuracy test. The Swagger/OpenAPI interface is available at `http://127.0.0.1:8000/docs` without adding a screenshot to the root README.

## Request recommendations

### Cold-start retrieval

```bash
curl -sS -X POST http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{
    "dataset": "movielens-1m",
    "user_id": "__portfolio_unknown_user__",
    "model": "rrf",
    "top_k": 5
  }' | python -m json.tool
```

Because this synthetic user is absent from the historical snapshot, `user_known` should be `false` and `fallback_reason` should be `unknown_user`. The recommendations are popularity-based; this does **not** test personalization.

### Historical-user reranking

Instead of guessing an identifier, the recorded demo script selects a user from the **local** snapshot with available collaborative history:

```bash
python -m scripts.portfolio_demo \
  --dataset amazon-video-games \
  --model logistic \
  --user-mode known \
  --top-k 5
```

This makes a real HTTP request and updates `docs/assets/serving-flow.gif`. No user identifier or raw history should be published. See the [demo guide](PORTFOLIO_DEMO.md) for replay mode and publication checks.

### Response fields

| Field | Meaning |
|:--|:--|
| `recommendations` | Ordered Top-K items, each with `rank`, `item_id`, `score`, `retrieval_rank`, `sources` |
| `model`, `score_type` | Selected method and the scale of the returned score |
| `candidate_count` | Actual number of retrieved candidates, not the configured maximum |
| `user_known`, `historical_items`, `positive_historical_items` | Availability of training-cutoff history |
| `known_collaborative_seeds`, `fallback_reason` | Collaborative retrieval and fallback diagnostics |
| `cutoff_utc` | Historical snapshot boundary |
| `timing_ms` | Retrieval, feature creation, scoring and internal total, excluding HTTP/network |

The API supports `rrf`, `logistic`, `lightgbm_classifier` and `lambdamart`. Omit `model` to use the dataset default in `configs/serving.toml`. The configured maximum is **50 recommendations** per request.

## Verify the deployment

```bash
python -m scripts.verify_docker
python -m scripts.verify_docker_parity
python -m scripts.verify_serving_robustness
```

`verify_docker` exercises all three real bundles and HTTP behavior. `verify_docker_parity` compares locally executed inference against the Docker service across datasets, models and history modes, with exact ranking checks and numerical score tolerance. `verify_serving_robustness` checks repeatability and rejection of invalid inputs. These are **model-serving tests**, not repeated final-test evaluations.

Inspect process-local monitoring:

```bash
curl -sS http://127.0.0.1:8000/metrics | python -m json.tool
```

The values are accumulated **per process** and reset on restart; do not interpret a single P95 observation as a load-test result. For aggregate local HTTP measurements use:

```bash
python -m scripts.benchmark_serving \
  --requests-per-dataset 200 --concurrency 1,4,8 --cold-fraction 0.25
```

See the published [serving report](../reports/serving/README.md#local-http-performance) and [generated workload table](../reports/serving/load_test.md).

## Diagnostics and troubleshooting

| Symptom | What it usually indicates | First check |
|:--|:--|:--|
| `docker: command not found` | Docker CLI not installed or not on `PATH` | `docker --version` and Docker Desktop state |
| Build fails installing `numpy==1.26.4` under Python 3.13 | Incompatible image Python/NumPy combination | Confirm the **actual** Dockerfile uses Python 3.12 and the frozen library versions |
| `ModuleNotFoundError: duckdb` at startup | A module imports DuckDB, but serving lock lacks it | Verify DuckDB is pinned in the active `requirements-serving-lock.txt`; rebuild image |
| `docker compose ps` lists no running service | Container exited or is restarting | `docker compose logs --tail=100` |
| `curl: (7) Failed to connect` | API not listening or container did not start | `docker compose ps`, logs and `lsof -nP -iTCP:8000 -sTCP:LISTEN` |
| Application fails while loading bundles | Missing, stale or incompatible artifacts | Check the three bundle directories and startup log; do not bypass integrity checks |
| `GET /` returns HTTP 404 | No root route is implemented | Use `/health` or `/docs` |

**Do not upgrade NumPy/scikit-learn/LightGBM merely to suppress dependency warnings.** The saved models were developed with NumPy 1.26.4, SciPy 1.14.1, scikit-learn 1.5.2 and LightGBM 4.6.0. The Docker image uses Python 3.12 for a compatible NumPy wheel. The tested local environment used Python 3.13.2; empirical numerical parity was checked, but model-persistence portability is not generally guaranteed.

## Deployment scope and safeguards

- Serve bundles from a **read-only bind mount**; do not bake local SQLite histories into the image or publish them as GitHub artifacts.
- The container runs as a **non-root user**, with a read-only root filesystem and a writable `/tmp` tmpfs.
- For optional local authentication, set `RECSYS_API_KEY` in a private environment variable and send it through `X-API-Key` for `/models`, `/recommend`, and `/metrics`. Never commit the key. `/health` and the API documentation remain public at the local interface.
- The service has **one Uvicorn worker** by default. High-concurrency performance degrades in the observed local benchmark. The repository does not demonstrate production rate limiting, TLS termination, external observability or a scaling SLO.
- The model catalog and user histories are **frozen** at training cutoffs. Recommendations do not incorporate new interactions until the system is explicitly rebuilt under a new evaluation protocol.

## Stop the service

```bash
docker compose down
```

This stops/removes the running container without deleting host-mounted model bundles. Do not use volume-removal commands or remove the `artifacts/serving/` directory unless intentionally rebuilding private artifacts.

[Back to the serving report](../reports/serving/README.md)
