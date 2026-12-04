# Recommendation API Demonstration

The portfolio includes a short, reproducible **request → retrieval → ranking → response** animation. The purpose is to demonstrate a real model-serving contract in a form that can be viewed quickly, without distributing private user histories or exposing a full Swagger screenshot on the project front page.

[Project overview](../README.md) · [Deployment guide](DEPLOYMENT.md) · [Serving architecture](../reports/serving/README.md) · [CI verification](CI_AND_TESTING.md)

![Four-scene recommendation demonstration](assets/serving-flow.gif)

## What the animation represents

| Scene | What is shown | Evidence source |
|:--|:--|:--|
| **Request** | Dataset, requested ranking method, Top-K and known/unknown historical profile state | HTTP request to `POST /recommend` |
| **Retrieval** | Popularity + Item–Item kNN pipeline, RRF candidate count and collaborative-history diagnostics | Aggregate fields in the API response |
| **Ranking** | Selected method and scores for returned items | Persisted model's response |
| **Response** | Ordered item IDs, scores and retrieval-source attribution | Returned Top-K ranking |

The GIF is a **four-scene visualization**, not a screen recording of individual internal operations. It summarizes API-observed metadata; it does **not** expose all retrieved candidates or claim to capture feature construction frame by frame.

## Record a fresh HTTP-backed demonstration

The live mode requires the Docker service to be running with three locally generated, read-only model bundles:

```bash
docker compose up -d
python -m scripts.verify_docker
python -m scripts.verify_docker_parity
```

For a real user with historical interactions, generate a new sanitized animation:

```bash
python -m scripts.portfolio_demo \
  --dataset amazon-video-games \
  --model logistic \
  --user-mode known \
  --top-k 5
```

The script chooses a candidate user **privately** from `artifacts/serving/amazon-video-games/snapshot.sqlite`, sends a real HTTP request and requires the returned profile to be known with at least one collaborative seed. It does not require that every displayed recommendation originate from the collaborative index. It then generates:

- `docs/assets/serving-flow.gif` — a **LIVE HTTP CAPTURE** visualization, suitable for versioning after review.
- `demo/output/response.json` — a local sanitized evidence summary (no user ID or raw interaction history); **keep this directory gitignored**.

The GIF uses model-specific scores and returned item IDs. A high classification score is **not** a calibrated probability unless its calibration has been separately evaluated.

## Demonstrate cold-start behavior

```bash
python -m scripts.portfolio_demo \
  --dataset movielens-1m \
  --model rrf \
  --user-mode unknown \
  --top-k 5
```

The program creates an intentionally unknown synthetic identifier. The expected behavior is `user_known = false` and `fallback_reason = unknown_user`, with popularity-based recommendations. This validates the fallback path, **not personalized filtering**.

## Replay the published response without Docker

For GitHub Actions and documentation preview, replay an existing **sanitized recorded response**:

```bash
python -m scripts.portfolio_demo \
  --from-json docs/examples/observed-movielens-logistic-coldstart.json \
  --gif docs/assets/serving-flow.gif \
  --json demo/output/response.json
```

The output is labeled **RECORDED RESPONSE REPLAY**. Replay mode is not equivalent to a fresh API request. It is intentionally the mode used by GitHub-hosted CI because model bundles and user histories are not distributed with the repository.

Rebuild the main scientific overview independently from the released aggregate results:

```bash
python -m scripts.plot_portfolio_results \
  --data reports/final/final_results.json \
  --output docs/assets/results-overview.svg
```

This command reads **already published final aggregates**, not raw held-out targets; no evaluation release is repeated.

## Publishing trustworthy portfolio evidence

- Show whether the animation is a **live capture** or a **recorded replay**; do not change the label manually.
- Inspect the generated figure and GIF before committing, including score displays and provenance text.
- Publish the shareable GIF and scientific aggregate plot, **not** the raw `snapshot.sqlite`, user IDs, private interaction records, access tokens or fitted-model bundles.
- Keep `demo/output/` excluded from Git even though the exporter strips user identifiers; its purpose is local verification rather than long-term public storage.
- Avoid claiming that a replay demonstrates real-time monitoring or that a retrieved score translates into causal CTR/revenue improvement.
- Preserve the test-release receipt and frozen experimental selection. A demo uses trained bundles, **not a new evaluation over reserved test labels**.

## Quick verification

```bash
python -m pytest tests/test_portfolio_demo.py -v
python -m scripts.plot_portfolio_results
```

These tests validate rendering/aggregates without the source datasets. Real model-serving smoke and parity checks remain separate; see [continuous integration and testing](CI_AND_TESTING.md).

[Back to the project overview](../README.md)
