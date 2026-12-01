# Stage 09 — Final held-out evaluation

**Status: selection frozen; final held-out test NOT YET RELEASED.**

The validation-only model-selection protocol passed its preflight without reading final-test target labels. The complete automated suite passed (**74 tests; 10 non-blocking dependency warnings**). Git tag **`final-selection-v1`** at commit `c93e459` records the frozen selection.

| Dataset | Frozen method | Validation NDCG@10 |
|:--|:--|--:|
| MovieLens 1M | RRF | 0.298247 |
| RetailRocket | RRF | 0.004482 |
| Amazon Video Games | Logistic Regression | 0.013735 |

These values are **validation metrics**, not final-test outcomes. They are not forecasts of final-test performance. The retained training-cutoff serving bundles and originally fitted models will be evaluated only once, after an explicit release authorization. No models are retrained using validation data under this protocol.

## Registered protocol

The detailed selection rule, evaluation metrics, deterministic sampling, provenance, irreversible release semantics, and post-release reporting procedure are recorded in **[PROTOCOL.md](PROTOCOL.md)**. The immutable validation decision is in **[validation_selection.md](validation_selection.md)** and its machine-readable fingerprints in `selection.lock.json`.

The Docker container has passed functional inference and local-vs-Docker numerical parity verification. Its Stage 09 HTTP throughput, latency, memory and fallback evaluations are documented separately in [the serving report](../serving/README.md) and do not access final-test labels.

