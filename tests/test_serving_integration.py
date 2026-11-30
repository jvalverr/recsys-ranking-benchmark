"""They verify feature parity between deployed snapshots and Stage 05 training logic."""
from __future__ import annotations

import pandas as pd
import numpy as np
import pytest


def test_snapshot_feature_parity_with_stage05(tmp_path):
    """They compare the SAME historical features for the SAME users and candidates.

    DuckDB/PyArrow are required to exercise the actual canonical Parquet pipeline.
    This test intentionally does not load the final test window.
    """
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")

    from recsys.candidates import generate_candidates
    from recsys.features import FEATURES, build_query_batch
    from recsys.inference import HistoryStore, historical_feature_frame
    from recsys.retrieval import RetrievalConfig, RetrievalIndex
    from recsys.serving import create_history_snapshot

    cutoff = pd.Timestamp("2024-01-06T00:00:00Z")
    events = pd.DataFrame([
        ("u1", "a", "2024-01-01", 5),
        ("u1", "b", "2024-01-02", 2),
        ("u2", "a", "2024-01-01", 5),
        ("u2", "c", "2024-01-02", 4),
        ("u3", "b", "2024-01-02", 5),
        ("u3", "c", "2024-01-03", 5),
        ("u4", "a", "2024-01-04", 5),
        ("u4", "d", "2024-01-05", 5),
        ("u1", "c", "2024-01-07", 5),
        ("u2", "b", "2024-01-08", 5),
    ], columns=["user_id", "item_id", "timestamp", "event_value"])
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    events["event_type"] = "rating"
    events["dataset"] = "movielens-1m"
    events["source_row"] = range(len(events))

    source = tmp_path / "events.parquet"
    training = tmp_path / "train.parquet"
    targets_file = tmp_path / "validation.parquet"
    events.to_parquet(source, index=False)
    labeled = events.copy()
    labeled["relevance_label"] = (labeled["event_value"] >= 4).astype(int)
    labeled.iloc[:8].to_parquet(training, index=False)
    labeled.iloc[8:].to_parquet(targets_file, index=False)
    pairs = labeled.iloc[:8].loc[lambda f: f.relevance_label.eq(1)]
    pairs = pairs.rename(columns={"timestamp": "last_event"})[
        ["user_id", "item_id", "last_event"]
    ]
    idx = RetrievalIndex.fit(pairs, RetrievalConfig(
        topk_neighbors=5, min_common_users=1, shrinkage=0.0,
        candidate_knn=4, candidate_popularity=4, final_k=2,
        max_pair_contributions=100, seen_policy="all",
    ))
    manifest = {
        "feedback_policy": "explicit_rating_ge_4",
        "configuration": {"rating_positive_threshold": 4.0},
    }
    snapshot = tmp_path / "snapshot.sqlite"
    stats = create_history_snapshot(
        dataset="movielens-1m", source_events=source, training=training,
        stage3=manifest, cutoff_utc=cutoff.isoformat(), target=snapshot,
    )
    assert stats["users"] == 4
    store = HistoryStore(snapshot)
    assert "c" not in store.user("u1").seen  # Future target was not leaked.

    item_last = (
        pairs.groupby("item_id")["last_event"].max().to_dict()
    )
    with duckdb.connect(":memory:") as con:
        con.execute("SET TimeZone='UTC'")
        batch = build_query_batch(
            con=con, source=source, targets_path=targets_file,
            cutoff=cutoff, index=idx, dataset="movielens-1m",
            modeling_manifest=manifest, item_last_positive=item_last,
            max_users=2, max_candidates=5, top_k=2, seed=42,
        )

    compared = 0
    for user_id in batch.targets:
        history = store.user(str(user_id))
        retrieval = generate_candidates(idx, set(history.positive),
                                        set(history.seen), idx.config)
        rows = retrieval.rows[:5]
        actual = historical_feature_frame(
            user_id=str(user_id), history=history, candidate_rows=rows,
            index=idx, item_last_positive=store.item_last_positive(
                [str(r["item_id"]) for r in rows]
            ), cutoff=cutoff, known_seed_count=retrieval.known_seed_items,
        )
        expected = batch.features.loc[
            batch.features.user_id.eq(str(user_id)), list(FEATURES)
        ].reset_index(drop=True)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(
            actual.to_numpy(dtype=float), expected.to_numpy(dtype=float),
            atol=1e-12, rtol=0,
        )
        compared += len(rows)
    assert compared > 0
