"""Expose an auditable recommendation service without consulting held-out labels."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter_ns
from typing import Literal
import logging
import os
import secrets

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from recsys.inference import METHODS

logger = logging.getLogger("recsys.api")
from recsys.serving import DATASETS, ModelRegistry, ServingMetrics, ServingSettings

DatasetName = Literal["movielens-1m", "retailrocket", "amazon-video-games"]
RankingMethod = Literal["rrf", "logistic", "lightgbm_classifier", "lambdamart"]


class RecommendationRequest(BaseModel):
    """They request real inference over a frozen historical model bundle."""
    model_config = ConfigDict(extra="forbid")
    dataset: DatasetName
    user_id: str = Field(min_length=1, max_length=128)
    top_k: int = Field(default=10, ge=1, le=500)
    model: RankingMethod | None = None

    @field_validator("user_id")
    @classmethod
    def no_blank_identifier(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("user_id must not be empty or whitespace")
        return trimmed


class RecommendationItem(BaseModel):
    rank: int
    item_id: str
    score: float
    retrieval_rank: int
    sources: list[str]


class RecommendationResponse(BaseModel):
    dataset: str
    user_id: str
    model: str
    score_type: str
    cutoff_utc: str
    top_k: int
    candidate_count: int
    user_known: bool
    historical_items: int
    positive_historical_items: int
    known_collaborative_seeds: int
    fallback_reason: str | None
    recommendations: list[RecommendationItem]
    timing_ms: dict[str, float]


def create_app(config_path: Path | None = None) -> FastAPI:
    """They load model bundles once per process and keep per-request profiles read-only."""
    config_path = Path(
        config_path or os.getenv("RECSYS_CONFIG", "configs/serving.toml")
    ).resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = ServingSettings.from_toml(config_path)
        app.state.settings = settings
        app.state.registry = ModelRegistry(settings)
        app.state.metrics = ServingMetrics()
        yield

    app = FastAPI(
        title="Two-Stage Recommendation API",
        version="0.8.0",
        description=(
            "Historical snapshot inference with Popularity, Item–Item kNN, "
            "RRF and three supervised rerankers. No final-test outcomes are used."
        ),
        lifespan=lifespan,
    )

    def authenticate(x_api_key: str | None = Header(default=None)) -> None:
        """They optionally restrict recommendation and monitoring endpoints by API key."""
        expected = os.getenv("RECSYS_API_KEY")
        if expected and (
            x_api_key is None or not secrets.compare_digest(x_api_key, expected)
        ):
            raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/health")
    def health(request: Request) -> dict:
        registry = request.app.state.registry
        return {
            "status": "ready" if registry.engines else "degraded",
            "datasets_loaded": len(registry.engines),
            "snapshot_serving": True,
            "updating_live": False,
        }

    @app.get("/models", dependencies=[Depends(authenticate)])
    def models(request: Request) -> dict:
        return {"datasets": list(request.app.state.registry.metadata.values()),
                "methods": list(METHODS)}

    @app.post(
        "/recommend",
        response_model=RecommendationResponse,
        dependencies=[Depends(authenticate)],
    )
    def recommend(payload: RecommendationRequest, request: Request) -> dict:
        registry = request.app.state.registry
        settings = request.app.state.settings
        metrics = request.app.state.metrics
        started = perf_counter_ns()

        try:
            if payload.top_k > settings.max_top_k:
                raise HTTPException(
                    status_code=422,
                    detail=f"top_k exceeds configured maximum {settings.max_top_k}",
                )
            if payload.dataset not in registry.engines:
                raise HTTPException(
                    status_code=404,
                    detail="No deployed serving bundle for requested dataset",
                )
            method = payload.model or registry.metadata[payload.dataset]["default_model"]
            answer = registry.get(payload.dataset).recommend(
                user_id=payload.user_id,
                model=method,
                top_k=payload.top_k,
            )
            metrics.record(
                elapsed_ms=(perf_counter_ns() - started) / 1e6,
                success=True,
                fallback=answer["fallback_reason"] is not None,
            )
            return answer
        except HTTPException:
            metrics.record(
                elapsed_ms=(perf_counter_ns() - started) / 1e6,
                success=False,
            )
            raise
        except Exception:
            # They log only the dataset and chosen method, not private user history.
            logger.exception("Model inference failed for dataset %s", payload.dataset)
            metrics.record(
                elapsed_ms=(perf_counter_ns() - started) / 1e6,
                success=False,
            )
            # They avoid leaking model paths, user profiles or stack traces over HTTP.
            raise HTTPException(status_code=503, detail="Recommendation inference unavailable")

    @app.get("/metrics", dependencies=[Depends(authenticate)])
    def metrics(request: Request) -> dict:
        return request.app.state.metrics.snapshot()

    return app


app = create_app()
