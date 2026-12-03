# Model-serving demo: request → retrieval → ranking → response

The goal is to show a working **two-stage model-serving pipeline**, not merely an HTTP documentation page. This demo uses the real FastAPI endpoint and renders an animated four-step walkthrough from the actual returned `POST /recommend` JSON.

## Prerequisites

1. Build the three Stage 08 bundles locally; `artifacts/serving/<dataset>/snapshot.sqlite` must be present. [Setup instructions](REPRODUCIBILITY.md).
2. Run `docker compose up --build -d` and confirm that `/health` reports three loaded datasets.
3. Run `python -m scripts.verify_docker` and `python -m scripts.verify_docker_parity` before recording.
4. Install the optional visual requirement: `python -m pip install -r requirements-portfolio.txt`.

## Capture a real known-user recommendation

```bash
python -m scripts.portfolio_demo \
  --dataset amazon-video-games \
  --model logistic \
  --user-mode known \
  --top-k 5
```

The script privately selects candidate users from `artifacts/serving/amazon-video-games/snapshot.sqlite`. It queries the running API and requires a known profile with at least one collaborative seed. It renders `docs/assets/serving-flow.gif` from the **actual HTTP output**. The sanitized JSON at `demo/output/response.json` is not intended for Git; no user ID or raw interaction history is written.

The resulting animation shows the selected model and returned scores. `candidate_count` is a property of the full candidate pool; the visualized rows are only the returned Top-K. The animation does not pretend to display internal candidates or a video trace of an internal process.

When complete, review the GIF and commit the animation to Git. Its footer reads **LIVE HTTP CAPTURE** for a newly recorded call.

## Repeatable cold-start demonstration

```bash
python -m scripts.portfolio_demo \
  --dataset movielens-1m \
  --model rrf \
  --user-mode unknown \
  --top-k 5
```

A synthetic user is absent from the training-time snapshot; the API correctly falls back to popularity. This is valid functional evidence of cold-start behavior, **not** evidence of personalized retrieval.

## Offline replay for CI and documentation previews

```bash
python -m scripts.portfolio_demo \
  --from-json docs/examples/observed-movielens-logistic-coldstart.json \
  --gif docs/assets/serving-flow.gif
```

The checked-in sample was reconstructed from a previously observed MovieLens Logistic Regression request. It intentionally omits user identifiers. Replay mode is deterministic as a storyboard but clearly labels itself as **RECORDED RESPONSE REPLAY**, not a fresh Docker execution.

## HTTP contract

```bash
curl -sS -X POST http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{
    "dataset": "amazon-video-games",
    "user_id": "__portfolio_coldstart__",
    "model": "logistic",
    "top_k": 5
  }'
```

The real response includes `recommendations`, `candidate_count`, `user_known`, `fallback_reason`, `known_collaborative_seeds`, `cutoff_utc` and separate stage timings (`retrieval`, `features`, `scoring`, `in_process_total`). Scores are model-specific: RRF reciprocal-rank scores and classifier scores should not be compared numerically as if they were calibrated on the same scale.

## Publication constraints

- Publish the GIF and **aggregate result plot**, not the SQLite snapshots, fitted estimators or raw events.
- Do not publish historical user identifiers, personal information, tokens or detailed profiles.
- The Docker image builds in CI **without** the private bundles; full inference verification requires local model artifacts.
- For scientific results, use `reports/final/final_results.json`. Do not run the read-once held-out evaluation again to create a demo.
