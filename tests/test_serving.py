"""They check cold-start serving, feature compatibility and API behavior without real datasets."""
from __future__ import annotations

from pathlib import Path
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix

from recsys.features import FEATURES
from recsys.inference import HistoryStore, InferenceEngine, historical_feature_frame
from recsys.serving import BundleError, ModelRegistry, ServingMetrics, ServingSettings
from api.main import create_app


class FakeIndex:
    """They preserve the Stage 04 sparse-index field contract in a tiny fixture."""
    item_ids = ["a", "b", "c", "d"]
    _positions = {item: i for i, item in enumerate(item_ids)}
    popularity = np.asarray([3., 2., 2., 1.])
    neighbors = csr_matrix(np.asarray([
        [0., 0.5, 0.5, 0.],
        [0.5, 0., 0.2, 0.],
        [0.5, 0.2, 0., 0.],
        [0., 0., 0., 0.],
    ]))
    config = SimpleNamespace(seen_policy="all")


class FakeEstimator:
    """They use reproducible deterministic scoring to isolate request behavior."""
    def predict_proba(self, frame):
        prob = np.clip(frame["log_item_support"].to_numpy() / 3.0, 0, 1)
        return np.column_stack([1 - prob, prob])

    def predict(self, frame):
        return frame["knn_score"].to_numpy()


class FakeModels:
    estimators = {
        "logistic": FakeEstimator(),
        "lightgbm_classifier": FakeEstimator(),
        "lambdamart": FakeEstimator(),
    }


def make_snapshot(path: Path):
    """They include one known user; no future targets appear in the database."""
    with sqlite3.connect(path) as con:
        con.executescript("""
            CREATE TABLE user_stats (user_id TEXT PRIMARY KEY,
                last_event_utc TEXT NOT NULL, last_positive_utc TEXT);
            CREATE TABLE user_items (user_id TEXT, item_id TEXT, positive INTEGER,
                PRIMARY KEY(user_id,item_id));
            CREATE TABLE item_last_positive (item_id TEXT PRIMARY KEY,
                last_positive_utc TEXT NOT NULL);
            INSERT INTO user_stats VALUES ('known','2024-01-02T00:00:00+00:00',
                '2024-01-02T00:00:00+00:00');
            INSERT INTO user_items VALUES ('known','a',1);
            INSERT INTO user_items VALUES ('known','b',0);
            INSERT INTO item_last_positive VALUES ('a','2024-01-01T00:00:00+00:00');
            INSERT INTO item_last_positive VALUES ('b','2024-01-02T00:00:00+00:00');
            INSERT INTO item_last_positive VALUES ('c','2024-01-02T00:00:00+00:00');
            INSERT INTO item_last_positive VALUES ('d','2024-01-02T00:00:00+00:00');
        """)


def fake_candidates(index, profile, seen, config):
    """They model retrieval over training-known items and enforce seen exclusion."""
    values = [
        {"item_id": i, "position": rank, "fusion_score": .5 / rank,
         "knn_score": .1 * rank, "popularity_score": 10 - rank,
         "popularity_rank": rank, "knn_rank": (rank if profile else None),
         "from_popularity": True, "from_knn": bool(profile)}
        for rank, i in enumerate(["a", "b", "c", "d"], start=1)
        if i not in seen
    ]
    return SimpleNamespace(rows=values, known_seed_items=len(profile & set(index.item_ids)))


@pytest.fixture
def engine(tmp_path, monkeypatch):
    make_snapshot(tmp_path / "snapshot.sqlite")
    monkeypatch.setattr("recsys.inference.generate_candidates", fake_candidates)
    return InferenceEngine(
        dataset="movielens-1m", cutoff_utc="2024-01-04T00:00:00+00:00",
        index=FakeIndex(), models=FakeModels(),
        history=HistoryStore(tmp_path / "snapshot.sqlite"),
        feature_names=tuple(FEATURES), candidate_budget=4,
    )


def test_known_user_excludes_seen_and_runs_real_feature_scoring(engine):
    result = engine.recommend(user_id="known", model="logistic", top_k=2)
    assert result["user_known"]
    assert result["fallback_reason"] is None
    assert result["historical_items"] == 2
    assert result["known_collaborative_seeds"] == 1
    assert [x["item_id"] for x in result["recommendations"]] == ["c", "d"]
    assert result["timing_ms"]["features"] >= 0
    assert all(np.isfinite(x["score"]) for x in result["recommendations"])


def test_unknown_user_falls_back_and_uses_rankings(engine):
    result = engine.recommend(user_id="absent", model="rrf", top_k=3)
    assert not result["user_known"]
    assert result["fallback_reason"] == "unknown_user"
    assert result["known_collaborative_seeds"] == 0
    assert result["candidate_count"] == 4
    assert [x["item_id"] for x in result["recommendations"]] == ["a", "b", "c"]


def test_feature_values_follow_training_schema(engine):
    history = engine.history.user("known")
    candidate = fake_candidates(engine.index, history.positive, history.seen,
                                engine.index.config).rows
    frame = historical_feature_frame(
        user_id="known", history=history, candidate_rows=candidate,
        index=engine.index, cutoff=engine.cutoff,
        item_last_positive=engine.history.item_last_positive(
            [x["item_id"] for x in candidate]), known_seed_count=1,
    )
    assert tuple(frame.columns) == tuple(FEATURES)
    assert frame["user_seen_count"].eq(2).all()
    assert frame["user_positive_count"].eq(1).all()
    assert frame["user_days_since_event"].eq(2).all()
    assert np.isfinite(frame.to_numpy(dtype=float)).all()


def test_refuse_future_feature_timestamps(engine):
    history = engine.history.user("known")
    with pytest.raises(ValueError, match="after the cutoff"):
        historical_feature_frame(
            user_id="known", history=history, index=engine.index,
            cutoff=engine.cutoff,
            candidate_rows=fake_candidates(engine.index, history.positive,
                                           history.seen, engine.index.config).rows,
            item_last_positive={"c": pd.Timestamp("2025-01-01", tz="UTC")},
            known_seed_count=1,
        )


def test_feature_contract_is_checked_at_startup(engine):
    with pytest.raises(ValueError, match="feature schema"):
        InferenceEngine(
            dataset="movielens-1m", cutoff_utc="2024-01-04T00:00:00+00:00",
            index=engine.index, models=engine.models, history=engine.history,
            feature_names=("wrong_feature",), candidate_budget=4,
        )


def test_tampered_model_bundle_rejected_before_joblib_load(tmp_path):
    folder = tmp_path / "movielens-1m"
    folder.mkdir()
    (folder / "snapshot.sqlite").write_bytes(b"damaged")
    (folder / "bundle.json").write_text(json.dumps({
        "schema_version": 1, "dataset": "movielens-1m",
        "feature_schema": list(FEATURES),
        "files_sha256": {"snapshot.sqlite": "incorrect"},
    }), encoding="utf-8")
    settings = ServingSettings(
        bundle_root=tmp_path, candidate_budget=200, max_top_k=50,
        default_models={}, require_bundle=True,
    )
    with pytest.raises(BundleError, match="incomplete|integrity"):
        ModelRegistry(settings)


def test_operational_metrics_exclude_user_ids():
    counter = ServingMetrics()
    counter.record(elapsed_ms=1.2, success=True, fallback=True)
    counter.record(elapsed_ms=3.3, success=False)
    result = counter.snapshot()
    assert result["requests_total"] == 2
    assert result["errors_total"] == 1
    assert result["fallback_requests"] == 1
    assert "user_id" not in result


def test_http_health_models_recommend_and_metrics(tmp_path, monkeypatch, engine):
    config = tmp_path / "serving.toml"
    config.write_text("""
        [serving]
        bundle_root = "artifacts/serving"
        candidate_budget = 4
        max_top_k = 3
        require_bundle = true
        [default_models]
        movielens-1m = "rrf"
    """, encoding="utf-8")
    # A real engine is injected into the HTTP boundary; no saved rankings are read.
    class Registry:
        def __init__(self, settings):
            self.engines = {"movielens-1m": engine}
            self.metadata = {"movielens-1m": {
                "dataset": "movielens-1m", "methods": ["rrf", "logistic",
                "lightgbm_classifier", "lambdamart"], "default_model": "rrf"}}
        def get(self, dataset):
            return self.engines[dataset]
    monkeypatch.setattr("api.main.ModelRegistry", Registry)
    app = create_app(config)
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ready"
        assert len(client.get("/models").json()["datasets"]) == 1
        result = client.post("/recommend", json={
            "dataset": "movielens-1m", "user_id": "known", "top_k": 2,
            "model": "logistic",
        })
        assert result.status_code == 200, result.text
        assert [x["item_id"] for x in result.json()["recommendations"]] == ["c", "d"]
        assert client.get("/metrics").json()["requests_total"] == 1
        assert client.post("/recommend", json={
            "dataset": "movielens-1m", "user_id": "missing", "top_k": 4,
        }).status_code == 422


def test_optional_api_key_blocks_unauthorized_requests(tmp_path, monkeypatch, engine):
    config = tmp_path / "serving.toml"
    config.write_text("[serving]\nbundle_root='artifacts/serving'\n"
                      "candidate_budget=4\nmax_top_k=3\n", encoding="utf-8")
    monkeypatch.setenv("RECSYS_API_KEY", "testing-token")
    class Registry:
        def __init__(self, settings):
            self.engines = {"movielens-1m": engine}
            self.metadata = {"movielens-1m": {"default_model": "rrf"}}
        def get(self, dataset):
            return self.engines[dataset]
    monkeypatch.setattr("api.main.ModelRegistry", Registry)
    with TestClient(create_app(config)) as client:
        body = {"dataset": "movielens-1m", "user_id": "known", "top_k": 1}
        assert client.post("/recommend", json=body).status_code == 401
        assert client.post("/recommend", json=body,
                           headers={"X-API-Key": "testing-token"}).status_code == 200
