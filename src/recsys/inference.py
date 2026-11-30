"""Serve historical, leakage-safe two-stage recommendations from frozen artifacts.

They reconstruct the exact Stage 05 feature schema without reading future labels.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
import sqlite3

import numpy as np
import pandas as pd

from recsys.candidates import generate_candidates
from recsys.features import FEATURES, _days_since
from recsys.ranking import RankingModels
from recsys.retrieval import RetrievalIndex

METHODS = ("rrf", "logistic", "lightgbm_classifier", "lambdamart")


@dataclass(frozen=True)
class UserHistory:
    """They keep historical user evidence separate from target labels and model fitting."""
    known: bool
    seen: frozenset[str]
    positive: frozenset[str]
    last_event: pd.Timestamp | None
    last_positive: pd.Timestamp | None


class HistoryStore:
    """They read one indexed user profile from a portable, immutable SQLite snapshot."""

    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(path)
        self.path = path.resolve()

    def _open(self) -> sqlite3.Connection:
        # Each request owns a separate read-only connection; there is no shared cursor.
        con = sqlite3.connect(f"{self.path.as_uri()}?immutable=1", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def user(self, user_id: str) -> UserHistory:
        with closing(self._open()) as con:
            stats = con.execute(
                "SELECT last_event_utc, last_positive_utc FROM user_stats WHERE user_id=?",
                (user_id,),
            ).fetchone()
            if stats is None:
                return UserHistory(False, frozenset(), frozenset(), None, None)
            pairs = con.execute(
                "SELECT item_id, positive FROM user_items WHERE user_id=?",
                (user_id,),
            ).fetchall()

        seen = frozenset(str(x["item_id"]) for x in pairs)
        positive = frozenset(str(x["item_id"]) for x in pairs if x["positive"])
        return UserHistory(
            True, seen, positive,
            pd.Timestamp(stats["last_event_utc"]) if stats["last_event_utc"] else None,
            pd.Timestamp(stats["last_positive_utc"]) if stats["last_positive_utc"] else None,
        )

    def item_last_positive(self, items: list[str]) -> dict[str, pd.Timestamp]:
        if not items:
            return {}
        # The candidate budget is capped by configuration, below SQLite's bind limit.
        with closing(self._open()) as con:
            placeholders = ",".join("?" for _ in items)
            rows = con.execute(
                f"SELECT item_id, last_positive_utc FROM item_last_positive "
                f"WHERE item_id IN ({placeholders})",
                items,
            ).fetchall()
        return {
            str(x["item_id"]): pd.Timestamp(x["last_positive_utc"])
            for x in rows
        }


def historical_feature_frame(
    *,
    user_id: str,
    history: UserHistory,
    candidate_rows: list[dict],
    index: RetrievalIndex,
    item_last_positive: dict[str, pd.Timestamp],
    cutoff: pd.Timestamp,
    known_seed_count: int,
) -> pd.DataFrame:
    """They reproduce the 19 Stage 05 features, in training order, using past events only.

    Future relevance, identifiers and label sources never appear in the model matrix.
    They check candidate IDs, timestamps and finite values before inference.
    """
    if cutoff.tzinfo is None:
        raise ValueError("Serving cutoff must be timezone-aware")

    items = [str(row["item_id"]) for row in candidate_rows]
    if len(items) != len(set(items)):
        raise ValueError("Duplicate item IDs in serving candidate pool")

    records = []
    for row in candidate_rows:
        item = str(row["item_id"])
        idx = index._positions.get(item)
        if idx is None:
            raise ValueError("An item outside the fitted retrieval catalog was returned")

        support = float(index.popularity[idx])
        neighbors = int(index.neighbors.indptr[idx + 1] - index.neighbors.indptr[idx])
        knn_score = float(row["knn_score"] or 0.0)
        pop_score = float(row["popularity_score"] or 0.0)
        pop_rank = row["popularity_rank"]
        knn_rank = row["knn_rank"]

        # They replicate Stage 05 rather than substituting alternative feature definitions.
        records.append({
            "log_item_support": float(np.log1p(support)),
            "log_item_neighbors": float(np.log1p(neighbors)),
            "item_days_since_positive": _days_since(
                cutoff, item_last_positive.get(item)
            ),
            "user_seen_count": float(len(history.seen)),
            "user_positive_count": float(len(history.positive)),
            "user_known_seed_count": float(known_seed_count),
            "user_days_since_event": _days_since(cutoff, history.last_event),
            "user_days_since_positive": _days_since(cutoff, history.last_positive),
            "user_has_history": float(bool(history.seen)),
            "user_has_positive_history": float(bool(history.positive)),
            "from_popularity": float(bool(row["from_popularity"])),
            "from_knn": float(bool(row["from_knn"])),
            "popularity_reciprocal_rank": (
                1.0 / (1 + int(pop_rank)) if pop_rank is not None else 0.0
            ),
            "knn_reciprocal_rank": (
                1.0 / (1 + int(knn_rank)) if knn_rank is not None else 0.0
            ),
            "log_popularity_score": float(np.log1p(pop_score)),
            "knn_score": knn_score,
            "fusion_score": float(row["fusion_score"]),
            "knn_score_x_log_user_positive": float(
                knn_score * np.log1p(len(history.positive))
            ),
            "popularity_score_x_log_user_seen": float(
                np.log1p(pop_score) * np.log1p(len(history.seen))
            ),
        })

    matrix = pd.DataFrame.from_records(records, columns=list(FEATURES))
    if len(matrix) and not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values are not allowed")
    return matrix


class InferenceEngine:
    """They combine a frozen retrieval model, Stage 05 rankers and a historical store."""

    def __init__(
        self, *, dataset: str, cutoff_utc: str, index: RetrievalIndex,
        models: RankingModels, history: HistoryStore, feature_names: tuple[str, ...],
        candidate_budget: int = 200,
    ):
        self.dataset = dataset
        self.cutoff = pd.Timestamp(cutoff_utc)
        if self.cutoff.tzinfo is None:
            raise ValueError("Prediction boundary must include a timezone")
        self.cutoff = self.cutoff.tz_convert("UTC")
        self.index = index
        self.models = models
        self.history = history
        self.candidate_budget = candidate_budget
        if candidate_budget < 1:
            raise ValueError("Candidate budget must be positive")
        if tuple(FEATURES) != tuple(feature_names):
            raise ValueError("Model feature schema differs from the Stage 05 feature contract")
        if set(METHODS[1:]) - set(models.estimators):
            raise ValueError("The ranking bundle lacks one or more expected estimators")

    def recommend(self, *, user_id: str, model: str, top_k: int) -> dict:
        """They provide real model inference, never a lookup of saved validation rankings."""
        if model not in METHODS:
            raise ValueError("Unsupported ranking method")
        if not 1 <= top_k <= self.candidate_budget:
            raise ValueError("Requested top_k exceeds serving candidate budget")

        start = perf_counter_ns()
        history = self.history.user(user_id)
        start_retrieval = perf_counter_ns()
        retrieved = generate_candidates(
            self.index, set(history.positive), set(history.seen), self.index.config
        )
        rows = retrieved.rows[:self.candidate_budget]
        if len({str(x["item_id"]) for x in rows}) != len(rows):
            raise ValueError("Serving candidate generation returned duplicate items")
        if self.index.config.seen_policy == "all" and any(
            str(x["item_id"]) in history.seen for x in rows
        ):
            raise ValueError("A historical seen item escaped the configured exclusion policy")
        retrieval_ms = (perf_counter_ns() - start_retrieval) / 1e6

        # A cold user has no collaborative seeds in the fitted training catalog.
        known_seeds = int(retrieved.known_seed_items)
        fallback = (
            "unknown_user" if not history.known
            else "no_positive_history" if not history.positive
            else "no_known_collaborative_seeds" if not known_seeds
            else None
        )

        feature_ms = 0.0
        scoring_ms = 0.0
        if model == "rrf":
            ordered = sorted(rows, key=lambda x: (int(x["position"]), str(x["item_id"])))
            scores = {str(x["item_id"]): float(x["fusion_score"]) for x in rows}
            score_type = "rrf_score"
        elif rows:
            t = perf_counter_ns()
            last_positive = self.history.item_last_positive(
                [str(x["item_id"]) for x in rows]
            )
            matrix = historical_feature_frame(
                user_id=user_id, history=history, candidate_rows=rows,
                index=self.index, item_last_positive=last_positive,
                cutoff=self.cutoff, known_seed_count=known_seeds,
            )
            feature_ms = (perf_counter_ns() - t) / 1e6
            t = perf_counter_ns()
            estimator = self.models.estimators[model]
            values = (
                estimator.predict(matrix)
                if model == "lambdamart"
                else estimator.predict_proba(matrix)[:, 1]
            )
            values = np.asarray(values, dtype=float)
            if values.shape != (len(rows),) or not np.isfinite(values).all():
                raise ValueError("Model produced invalid candidate scores")
            scores = {str(row["item_id"]): float(score) for row, score in zip(rows, values)}
            ordered = sorted(rows, key=lambda x: (-scores[str(x["item_id"])], str(x["item_id"])))
            scoring_ms = (perf_counter_ns() - t) / 1e6
            score_type = "ranking_score" if model == "lambdamart" else "classifier_score"
        else:
            scores, ordered = {}, []
            score_type = "ranking_score" if model == "lambdamart" else "classifier_score"

        result = []
        for rank, row in enumerate(ordered[:top_k], start=1):
            item = str(row["item_id"])
            result.append({
                "rank": rank, "item_id": item,
                "score": scores[item],
                "retrieval_rank": int(row["position"]),
                "sources": [
                    name for name, key in (
                        ("popularity", "from_popularity"),
                        ("knn", "from_knn"),
                    ) if row[key]
                ],
            })

        return {
            "dataset": self.dataset, "user_id": user_id,
            "model": model, "score_type": score_type,
            "cutoff_utc": self.cutoff.isoformat(),
            "top_k": top_k, "candidate_count": len(rows),
            "user_known": history.known,
            "historical_items": len(history.seen),
            "positive_historical_items": len(history.positive),
            "known_collaborative_seeds": known_seeds,
            "fallback_reason": fallback,
            "recommendations": result,
            "timing_ms": {
                "retrieval": round(retrieval_ms, 4),
                "features": round(feature_ms, 4),
                "scoring": round(scoring_ms, 4),
                "in_process_total": round((perf_counter_ns() - start) / 1e6, 4),
            },
        }
