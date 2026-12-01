"""They test validation-only selection, deterministic inference metrics and the release gate."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from recsys.final_protocol import (
    bootstrap_ci, select_from_validation, verify_lock,
)
from scripts import final_evaluation as cli


def validation_summary():
    return {
        "split": "validation",
        "model_metric_intervals": [
            {"method": name, "metric": "ndcg", "mean": .2 + i / 100}
            for i, name in enumerate(("rrf", "logistic", "lightgbm_classifier", "lambdamart"))
        ],
        "paired_comparisons_vs_rrf": [
            {"method": "logistic", "metric": "ndcg", "mean_difference": .03,
             "ci_low": .005, "p_value_holm": .01},
            {"method": "lightgbm_classifier", "metric": "ndcg", "mean_difference": .04,
             "ci_low": -.005, "p_value_holm": .001},
            {"method": "lambdamart", "metric": "ndcg", "mean_difference": -.02,
             "ci_low": -.05, "p_value_holm": .004},
        ],
    }


def test_selects_only_supported_positive_holm_difference():
    """They reject negative deltas and improvements with CIs crossing zero."""
    report = validation_summary()
    assert select_from_validation(report, .05)["method"] == "logistic"
    report["paired_comparisons_vs_rrf"][0]["ci_low"] = -.001
    assert select_from_validation(report, .05)["method"] == "rrf"


def test_selection_rejects_final_test_source_and_incomplete_comparisons():
    report = validation_summary()
    report["split"] = "test"
    with pytest.raises(ValueError, match="validation"):
        select_from_validation(report, .05)
    report["split"] = "validation"
    report["paired_comparisons_vs_rrf"].pop()
    with pytest.raises(ValueError, match="three"):
        select_from_validation(report, .05)


def test_bootstrap_deterministic():
    values = np.array([0., 1., .25, .5, .75, .1])
    assert bootstrap_ci(values, 300, 42) == bootstrap_ci(values, 300, 42)
    a, b = bootstrap_ci(np.ones(15) * .2, 200, 11)
    assert a == pytest.approx(.2) and b == pytest.approx(.2)


def test_preflight_validates_locked_sources_without_opening_test(tmp_path):
    """They verify filenames exist but never read or hash held-out Parquet before release."""
    from recsys.final_protocol import DATASETS, file_sha
    source = tmp_path / "source.py"
    source.write_text("original", encoding="utf-8")
    for dataset in DATASETS:
        path = tmp_path / f"data/processed/{dataset}/modeling/test.parquet"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"unopened_test_bytes")
        bundle = tmp_path / f"artifacts/serving/{dataset}/bundle.json"
        bundle.parent.mkdir(parents=True)
        bundle.write_text('{"cutoff_utc":"2020-01-01T00:00:00+00:00"}')
    lock = {
        "test_labels_consulted": False,
        "choices": {d: {"method": "rrf", "bundle_cutoff_utc": "2020-01-01T00:00:00+00:00"}
                    for d in DATASETS},
        "input_sha256": {"source.py": file_sha(source)},
    }
    verify_lock(tmp_path, lock, tagged=False)
    source.write_text("mutated", encoding="utf-8")
    with pytest.raises(ValueError, match="Locked file changed"):
        verify_lock(tmp_path, lock, tagged=False)


def test_authorized_release_creates_irreversible_receipt_before_read(tmp_path, monkeypatch):
    """They refuse a second attempt even when an authorized test read fails."""
    root = tmp_path
    (root / "reports/final").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    lockfile = root / "reports/final/selection.lock.json"
    lockfile.write_text('{"config":{"users_per_dataset":1000,"seed":42},"choices":{"movielens-1m":{"method":"rrf"}}}')
    stage3 = root / "data/processed/movielens-1m/modeling/test.parquet"
    stage3.parent.mkdir(parents=True)
    stage3.write_bytes(b"held_out_bytes")
    monkeypatch.setattr(cli, "do_preflight", lambda root, tagged: (
        {"config": {"users_per_dataset": 1000, "seed": 42},
         "choices": {"movielens-1m": {"method": "rrf"}}},
        SimpleNamespace(get=lambda dataset: object()),
    ))

    def guarded_read(file, n, seed):
        assert (root / "reports/final/test_attempt.json").is_file()
        raise RuntimeError("simulated read failure")

    monkeypatch.setattr(cli, "load_test_targets", guarded_read)
    with pytest.raises(PermissionError):
        cli.do_release(root, "invalid")
    assert not (root / "reports/final/test_attempt.json").exists()
    with pytest.raises(RuntimeError, match="simulated"):
        cli.do_release(root, "I_AUTHORIZE_ONE_TIME_FINAL_TEST")
    assert (root / "reports/final/test_attempt.json").is_file()
    with pytest.raises(FileExistsError):
        cli.do_release(root, "I_AUTHORIZE_ONE_TIME_FINAL_TEST")


def test_test_user_sampling_is_seeded_and_positive_only(tmp_path):
    """They execute this optional integration check when DuckDB/PyArrow are installed."""
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import pandas as pd
    from recsys.final_protocol import load_test_targets
    file = tmp_path / "test.parquet"
    pd.DataFrame([
        ("u1", "a", 1), ("u1", "b", 0), ("u2", "b", 1),
        ("u3", "a", 1), ("u3", "d", 1), ("u4", "x", 0),
    ], columns=["user_id", "item_id", "relevance_label"]).to_parquet(file)
    first = load_test_targets(file, 2, 42)
    second = load_test_targets(file, 2, 42)
    assert first == second and len(first) == 2
    assert all(values and user != "u4" for user, values in first.items())


def test_final_metrics_include_zero_candidate_users(monkeypatch):
    """They macro-average cold users and never inflate recall by dropping failures."""
    from recsys.final_protocol import evaluate_dataset
    from types import ModuleType

    candidates = ModuleType("recsys.candidates")
    candidates.generate_candidates = lambda index, positives, seen, config: (
        SimpleNamespace(rows=[{"item_id": "a"}, {"item_id": "b"}])
        if positives else SimpleNamespace(rows=[])
    )
    evaluation = ModuleType("recsys.evaluation")

    def topk_metrics(items, targets, k):
        hits = len(set(items[:k]) & targets)
        return {"ndcg": float(hits), "recall": hits / len(targets),
                "map": float(hits), "observed_precision": hits / k}

    evaluation.topk_metrics = topk_metrics
    monkeypatch.setitem(sys.modules, "recsys.candidates", candidates)
    monkeypatch.setitem(sys.modules, "recsys.evaluation", evaluation)
    profiles = {
        "u1": SimpleNamespace(known=True, positive={"a"}, seen={"a"}),
        "u2": SimpleNamespace(known=False, positive=set(), seen=set()),
    }

    class FakeEngine:
        candidate_budget = 200
        index = SimpleNamespace(item_ids=["a", "b", "c"], config=object())
        history = SimpleNamespace(user=lambda user: profiles[user])

        def recommend(self, *, user_id, model, top_k):
            return {
                "recommendations": ([{"item_id": "b"}] if user_id == "u1" else []),
                "candidate_count": (2 if user_id == "u1" else 0),
                "fallback_reason": (None if user_id == "u1" else "unknown_user"),
            }

    summary, frame = evaluate_dataset(
        FakeEngine(), {"u1": {"b"}, "u2": {"c"}},
        {"method": "rrf", "top_k": 10, "bootstrap_replicates": 100,
         "seed": 42, "min_segment_users": 2},
    )
    assert len(frame) == 2
    assert summary["users"] == 2
    assert summary["metrics"]["ndcg"]["mean"] == pytest.approx(.5)
    assert summary["candidate_recall_micro"] == pytest.approx(.5)
    assert summary["user_coverage"] == pytest.approx(.5)
    assert summary["fallback_rate"] == pytest.approx(.5)


def test_complete_release_is_write_once_on_synthetic_parquet(tmp_path, monkeypatch):
    """They test the full release transaction on tiny fixtures; real held-out data are never used."""
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import pandas as pd
    from recsys.final_protocol import DATASETS

    root = tmp_path
    (root / "reports/final").mkdir(parents=True)
    (root / "data/processed").mkdir(parents=True)
    (root / "reports/final/selection.lock.json").write_text(
        json.dumps({"test_labels_consulted": False}), encoding="utf-8"
    )
    for dataset in DATASETS:
        test_path = root / f"data/processed/{dataset}/modeling/test.parquet"
        test_path.parent.mkdir(parents=True)
        pd.DataFrame({
            "user_id": ["u1", "u2", "u3", "u4"],
            "item_id": ["i1", "i2", "i3", "i4"],
            "relevance_label": [1, 1, 1, 1],
        }).to_parquet(test_path, index=False)

    lock = {
        "config": {"users_per_dataset": 3, "seed": 42, "bootstrap_replicates": 100,
                   "top_k": 10, "min_segment_users": 2},
        "evaluation_policy": "fixture_frozen_original_training_cutoff",
        "choices": {d: {"method": "rrf", "validation_ndcg_at_10": .2}
                    for d in DATASETS},
    }
    monkeypatch.setattr(cli, "do_preflight", lambda root, tagged: (
        lock, SimpleNamespace(get=lambda dataset: object()),
    ))

    def fixture_evaluate(engine, targets, config):
        assert len(targets) == 3 and config["method"] == "rrf"
        metrics = {metric: {"mean": .3, "ci_low": .2, "ci_high": .4}
                   for metric in ("ndcg", "map", "recall", "observed_precision")}
        return ({"metrics": metrics, "users": 3, "candidate_recall_micro": .5,
                 "target_catalog_coverage": 1.0, "user_coverage": 1.0,
                 "fallback_rate": .25},
                pd.DataFrame({"user_id": list(targets), "ndcg": [0., .5, .4]}))

    monkeypatch.setattr(cli, "evaluate_dataset", fixture_evaluate)
    cli.do_release(root, "I_AUTHORIZE_ONE_TIME_FINAL_TEST")
    assert (root / "reports/final/test_attempt.json").is_file()
    assert (root / "reports/final/final_results.json").is_file()
    assert "Test - Validation" in (root / "reports/final/README.md").read_text()
    for dataset in DATASETS:
        assert (root / f"data/processed/{dataset}/final_test/per_user_metrics.parquet").is_file()
    with pytest.raises(FileExistsError):
        cli.do_release(root, "I_AUTHORIZE_ONE_TIME_FINAL_TEST")
