"""Test reproducible Stage 10 visual evidence without requiring Docker or raw data."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.portfolio_demo import (
    known_user_candidates,
    public_summary,
    render_flow_gif,
)
from scripts.plot_portfolio_results import build_figure


def _response():
    return {
        "dataset": "movielens-1m", "model": "logistic", "user_id": "secret-123",
        "score_type": "classifier_score", "top_k": 5, "candidate_count": 100,
        "user_known": True, "known_collaborative_seeds": 7,
        "fallback_reason": None, "cutoff_utc": "2000-11-22T03:06:26+00:00",
        "recommendations": [
            {"rank": 1, "item_id": "2858", "score": .8154,
             "retrieval_rank": 1, "sources": ["popularity", "knn"]},
            {"rank": 2, "item_id": "260", "score": .78,
             "retrieval_rank": 2, "sources": ["popularity"]},
        ],
    }


def test_public_summary_excludes_user_identity_and_history():
    result = public_summary(_response(), mode="known", provenance="live_http")
    serialized = json.dumps(result)
    assert "secret-123" not in serialized
    assert "user_id" not in result
    assert result["candidate_count"] == 100
    assert result["recommendations"][0]["sources"] == ["popularity", "knn"]
    assert result["provenance"] == "live_http"


def test_animated_gif_contains_all_four_frames(tmp_path: Path):
    pil = pytest.importorskip("PIL")
    result = public_summary(_response(), mode="known", provenance="live_http")
    file = tmp_path / "flow.gif"
    render_flow_gif(result, file)
    assert file.is_file() and file.stat().st_size > 1000
    with pil.Image.open(file) as image:
        assert image.n_frames == 4
        assert image.size == (1080, 560)


def test_known_user_lookup_uses_positive_snapshot_support(tmp_path: Path):
    file = tmp_path / "artifacts/serving/movielens-1m/snapshot.sqlite"
    file.parent.mkdir(parents=True)
    with sqlite3.connect(file) as con:
        con.execute("CREATE TABLE user_items (user_id TEXT, item_id TEXT, positive INT)")
        for i in range(7):
            con.execute("INSERT INTO user_items VALUES (?,?,?)", ("historical", f"i{i}", 1))
        con.execute("INSERT INTO user_items VALUES (?,?,?)", ("no-history", "i0", 0))
    assert known_user_candidates(tmp_path, "movielens-1m") == ["historical"]


def test_figure_from_public_aggregate_does_not_need_test_parquet(tmp_path: Path):
    pytest.importorskip("matplotlib")
    payload = {
        "policy": "frozen_original_train_cutoff_no_refit_no_validation_history",
        "dataset_results": {
            key: {"method": "rrf", "validation_ndcg_at_10": .05,
                  "metrics": {"ndcg": {"mean": .04}},
                  "candidate_recall_micro": .2,
                  "target_catalog_coverage": .8,
                  "fallback_rate": .3}
            for key in ("movielens-1m", "retailrocket", "amazon-video-games")
        },
    }
    file = tmp_path / "overview.svg"
    build_figure(payload, file)
    assert file.is_file()
    assert b"<svg" in file.read_bytes()[:500]
