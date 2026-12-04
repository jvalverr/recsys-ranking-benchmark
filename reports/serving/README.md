# Recommendation Serving: Architecture, Verification and Performance

The repository includes a **working, containerized recommendation API** that loads the fitted retrieval indexes, frozen user-history snapshots and ranking models for three public datasets. It produces **new Top-K rankings on demand**; responses are not replayed validation predictions.

**Implementation:** FastAPI · SQLite historical profiles · Popularity + Item–Item kNN · Reciprocal Rank Fusion (RRF) · Logistic Regression · LightGBM Classifier · LambdaMART · Docker Compose.

[Project overview](../../README.md) · [Deployment guide](../../docs/DEPLOYMENT.md) · [Reproducibility](../../docs/REPRODUCIBILITY.md) · [CI and testing](../../docs/CI_AND_TESTING.md) · [Demo](../../docs/PORTFOLIO_DEMO.md)

## Delivery summary

| Capability | Evidence |
|:--|:--|
| Historical inference | Three snapshot-based bundles created with training-cutoff data |
| Bundle integrity | Ten artifact files verified per dataset |
| HTTP API | Readiness, model discovery, ranking and process-local metrics endpoints |
| Functional correctness | Cold start, history-aware retrieval, supervised ranking and error handling verified against real bundles |
| Cross-runtime behavior | Local Python 3.13.2 and Docker Python 3.12 inference compared numerically; parity test passed |
| Docker deployment | Image built, Compose service started, all three bundles loaded, `GET /health` ready |
| Load exercise | **1,800/1,800** requests succeeded in the reported localhost benchmark |
| Continuous integration | GitHub Actions Python-fixture tests and Docker-image build succeeded after dependency alignment |

The last locally reported complete test suite was **74 passed** before additional portfolio-specific checks. This is a historical test count, **not** a claim about the number of tests in the latest CI run; see the [workflow](../../.github/workflows/ci.yml) for its live status.

## Serving architecture

```mermaid
flowchart LR
    A[POST /recommend] --> B[Historical profile in SQLite]
    B --> C[Popularity and Item–Item kNN]
    C --> D[RRF candidate fusion]
    D --> E{Requested method}
    E -->|RRF| G[Top-K response]
    E -->|Supervised| F[19 historical features]
    F --> H[Persisted ranker]
    H --> G
```

The service looks up historical user-item interactions, retrieves a bounded set of unique candidates, applies the configured seen-item policy and scores candidates with the requested method. A supervised request uses the **same 19-feature order and meaning** as the training pipeline. The API returns ranked item IDs, model-specific scores, retrieval ranks and sources, history availability, fallback reason and timing components.

Unknown users receive a **popularity-based fallback**. A known user can also fall back if no usable positive history is available in the collaborative catalog. The service uses **immutable histories from the original training cutoff**, not a live feature store. It does not ingest new events, update the catalog or retrain models between requests.

### Frozen serving bundles

| Dataset | Training cutoff (UTC) | Historical users | Indexed user–item pairs | Verified artifacts |
|:--|:--|--:|--:|--:|
| MovieLens 1M | 2000-11-22 03:06:26 | 4,870 | 700,144 | 10 |
| RetailRocket | 2015-08-02 23:30:55.147 | 978,921 | 1,496,559 | 10 |
| Amazon Video Games | 2018-08-21 20:12:10.484 | 79,333 | 570,210 | 10 |

Bundles live under `artifacts/serving/<dataset>/` and contain a manifest (`bundle.json`), the frozen history database (`snapshot.sqlite`), a retrieval index and fitted ranking models. User and item counts represent pre-cutoff artifacts, **not** all identifiers in the original datasets. Historical interactions are private local artifacts and must not be committed to Git or copied into Docker image layers.

## HTTP contract

| Method and endpoint | Behavior | Authentication |
|:--|:--|:--|
| `GET /health` | Readiness and count of loaded datasets | Public |
| `GET /models` | Deployed datasets, methods and model defaults | Optional API key |
| `POST /recommend` | Retrieve candidates and return freshly ranked Top-K items | Optional API key |
| `GET /metrics` | Process-local request, error, fallback and latency aggregates | Optional API key |

Start the application with the [Docker guide](../../docs/DEPLOYMENT.md). With the container running:

```bash
curl -sS http://127.0.0.1:8000/health

curl -sS -X POST http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"dataset":"movielens-1m","user_id":"__demo_unknown_user__","model":"rrf","top_k":5}'
```

The response contains `dataset`, `model`, `candidate_count`, `user_known`, `fallback_reason`, a `recommendations` array and `timing_ms`. The example deliberately exercises **cold start**; it is not a personalized recommendation. For a true historical-user request, use the [demonstration script](../../docs/PORTFOLIO_DEMO.md).

The configured budget (200) is an **upper bound**, not a guarantee of 200 candidates. The effective pool depends on the retrieval index and source allocations. Scores from RRF and classification models are not directly comparable numerical quantities.

### Configuration and access control

`configs/serving.toml` provides the three default methods: **RRF** for MovieLens and RetailRocket, and **Logistic Regression** for Amazon. The API also accepts explicit requests for all four implemented methods. The maximum requested Top-K is configured as **50**, enforced by the application even if the request schema accepts a larger initial range.

Docker Compose publishes only `127.0.0.1:8000`; it mounts the local serving bundles **read-only**, runs as a non-root user and uses a read-only container filesystem. When `RECSYS_API_KEY` is set, `/models`, `/recommend` and `/metrics` require the matching `X-API-Key` header. `/health` and `/docs` remain accessible without that header.

This is a **local research/portfolio deployment**, not an externally hardened public API. See [deployment limitations](../../docs/DEPLOYMENT.md#deployment-scope-and-safeguards).

## Verification evidence

The locally executed functional verification completed successfully:

```text
PASS: Container-internal health
PASS: Health, models and metrics endpoints
PASS: Cold-start fallback on all three datasets
PASS: Persisted Logistic Regression scoring
PASS: Historical-user collaborative retrieval and reranking
PASS: HTTP 422 rejection of invalid requests
PASS: Operational counters
DOCKER INFERENCE SMOKE TEST: PASSED
```

A separate **24-scenario** parity check compared three datasets × four ranking methods × two historical-user states across the local runtime and Docker API. It checked identifiers and ranking order exactly, and score equivalence within declared numerical tolerances. The user confirmed successful execution. This provides **empirical** cross-runtime compatibility for tested artifacts; it does not promise compatibility for arbitrary Python or package upgrades.

Run these checks only on a machine containing the generated private bundles:

```bash
python -m scripts.verify_docker
python -m scripts.verify_docker_parity
python -m scripts.verify_serving_robustness
```

The resilience script also checks repeatability, malformed requests and readiness following rejected requests. Its aggregate output is `robustness.json`; the parity check writes `docker_inference_parity.json`. Both are intended to exclude individual user identifiers.

## Local HTTP performance

The reported workload used the **preselected model per dataset**, 200 requests per concurrency point, concurrency levels **1, 4 and 8**, and a **25% synthetic-unknown-user fraction**. It was executed against localhost, independently of the held-out evaluation labels.

| Dataset / model | P95 at 1 client | P95 at 4 clients | P95 at 8 clients | Throughput at 4 clients | Successes |
|:--|--:|--:|--:|--:|--:|
| MovieLens / RRF | **3.56 ms** | 17.11 ms | 199.66 ms | 370.67 req/s | 600/600 |
| RetailRocket / RRF | **4.62 ms** | 18.45 ms | 194.97 ms | **408.57 req/s** | 600/600 |
| Amazon / Logistic Regression | **8.05 ms** | 26.24 ms | 88.69 ms | 212.58 req/s | 600/600 |

**Overall: 1,800 successful requests, zero observed HTTP errors.** The primary performance finding is an unfavorable **tail-latency and throughput shift at concurrency 8**. The recorded measurements do not establish a sustainable service capacity or prove that model complexity alone caused the slowdown.

- Client HTTP latency includes request/response handling and JSON transfer on localhost; it is **not** the same as `timing_ms.in_process_total` or the earlier reranking-only timing.
- Throughput is successful HTTP requests divided by the elapsed measurement window.
- `urllib` connection reuse is not guaranteed, and each cohort is a single local experimental run.
- The load script also samples **container cgroup memory (including cache)**. Actual memory values are retained in the generated reports; no unobserved memory peak is claimed here.
- Fallback frequency depends on the artificial mix of known and unknown users, not on deployment-wide real traffic.

**Full measurement records:** [Human-readable load results](load_test.md) · [Raw aggregate load data](load_test.json) · [Robustness checks](robustness.json). These are generated artifacts, not reconstructed values. The recorded P95 plots are [MovieLens](figures/movielens-1m_http_p95.svg), [RetailRocket](figures/retailrocket_http_p95.svg) and [Amazon Video Games](figures/amazon-video-games_http_p95.svg).

Reproduce the operational experiment:

```bash
python -m scripts.benchmark_serving \
  --requests-per-dataset 200 \
  --concurrency 1,4,8 \
  --cold-fraction 0.25

python -m scripts.plot_final_evaluation
```

## Engineering conclusions and limitations

**Delivered:** a two-stage retrieval/ranking API, three verified serving bundles, Docker packaging, supervised inference, demonstrated cold-start fallback, functional parity, an automated CI workflow and measured local HTTP performance.

**Not demonstrated:** live profile updates, online learning, external orchestration, horizontal scaling, internet-facing SLAs, production monitoring/alerting, end-user A/B testing or measured commercial impact. CI builds the image **without private bundles**; authentic inference is verified separately on the local Docker deployment containing those bundles.

The scientific study documents why the system is not equally effective across datasets. Evaluation quality and service reliability are **different questions**: see [final results](../final/README.md) and [scientific interpretation](../final/INTERPRETATION.md). Future development could address candidate availability, active-catalog refresh, traffic-aware serving and load characterization, but those changes are **not** part of the frozen evaluated model.

[Back to the project overview](../../README.md)
