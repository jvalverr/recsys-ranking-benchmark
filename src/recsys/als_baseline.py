"""Optional, resource-bounded implicit ALS retrieval using training positives only."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class ALSConfig:
    enabled: bool = False
    factors: int = 32
    regularization: float = 0.05
    alpha: float = 20.0
    iterations: int = 15
    min_user_events: int = 3
    min_item_users: int = 3
    max_train_users: int = 100_000
    max_train_items: int = 40_000
    max_matrix_nnz: int = 2_000_000
    max_factor_memory_mb: int = 256
    num_threads: int = 4
    seed: int = 42

    def __post_init__(self):
        counts = (
            "factors",
            "iterations",
            "min_user_events",
            "min_item_users",
            "max_train_users",
            "max_train_items",
            "max_matrix_nnz",
            "max_factor_memory_mb",
            "num_threads",
        )

        if any(
            not isinstance(getattr(self, name), int)
            or getattr(self, name) < 1
            for name in counts
        ):
            raise ValueError(
                "ALS resource and training parameters must be positive integers"
            )

        if not np.isfinite(self.alpha) or self.alpha <= 1:
            raise ValueError(
                "ALS alpha must be finite and greater than one"
            )

        if (
            not np.isfinite(self.regularization)
            or self.regularization <= 0
        ):
            raise ValueError(
                "ALS regularization must be positive"
            )

    @classmethod
    def from_dict(cls, values: dict) -> "ALSConfig":
        unexpected = set(values) - {
            f.name for f in fields(cls)
        }

        if unexpected:
            raise ValueError(
                f"Unknown ALS keys: {sorted(unexpected)}"
            )

        return cls(**values)


def load_als_pairs(
    train_path: Path,
    config: ALSConfig,
) -> pd.DataFrame:
    """They cap the ALS user/item population inside DuckDB BEFORE pandas materialization."""
    import duckdb

    with duckdb.connect(":memory:") as con:
        rows = con.execute(
            """
            WITH positives AS (
                SELECT DISTINCT
                    CAST(user_id AS VARCHAR) AS user_id,
                    CAST(item_id AS VARCHAR) AS item_id
                FROM read_parquet(?)
                WHERE relevance_label = 1
            ),

            supported_items AS (
                SELECT item_id, COUNT(*) AS support
                FROM positives GROUP BY item_id
                HAVING COUNT(*) >= ?
                ORDER BY support DESC, item_id
                LIMIT ?
            ),

            supported_users AS (
                SELECT p.user_id, COUNT(*) AS support
                FROM positives p
                JOIN supported_items i USING (item_id)
                GROUP BY p.user_id
                HAVING COUNT(*) >= ?
                ORDER BY md5(p.user_id || ?), p.user_id
                LIMIT ?
            )

            SELECT p.user_id, p.item_id
            FROM positives p
            JOIN supported_items i USING (item_id)
            JOIN supported_users u USING (user_id)
            LIMIT ?
            """,
            [
                str(train_path),
                config.min_item_users,
                config.max_train_items,
                config.min_user_events,
                f":{config.seed}",
                config.max_train_users,
                config.max_matrix_nnz + 1,
            ],
        ).df()

    if len(rows) > config.max_matrix_nnz:
        raise ValueError(
            "ALS positive-pair budget exceeded. "
            "Reduce max_train_users / max_train_items "
            "or raise max_matrix_nnz after checking available RAM."
        )

    if rows.empty:
        raise ValueError(
            "No eligible training positives remain for ALS"
        )

    return rows


class ALSRetriever:
    """They freeze item factors and fold in users from pre-window history only."""

    def __init__(
        self,
        model,
        item_ids: list[str],
        config: ALSConfig,
        stats: dict,
    ):
        self.model = model
        self.item_ids = item_ids
        self.config = config
        self.stats = stats

        self.positions = {
            item: i
            for i, item in enumerate(item_ids)
        }

        self.factors = np.asarray(
            model.item_factors,
            dtype=np.float64,
        )

        if self.factors.shape != (
            len(item_ids),
            config.factors,
        ):
            raise ValueError(
                "ALS item-factor dimensions disagree with frozen catalog"
            )

        self._yty = self.factors.T @ self.factors

    @classmethod
    def fit(
        cls,
        pairs: pd.DataFrame,
        config: ALSConfig,
    ) -> "ALSRetriever":
        """They fit an explicit implicit-feedback ALS baseline, not a proxy SVD model."""
        try:
            from implicit.cpu.als import AlternatingLeastSquares
        except ImportError as exc:
            raise ImportError(
                "Optional ALS requires "
                "`python -m pip install 'implicit>=0.7,<0.9'`"
            ) from exc

        cleaned = (
            pairs[["user_id", "item_id"]]
            .dropna()
            .drop_duplicates()
            .copy()
        )

        cleaned["user_id"] = (
            cleaned.user_id.astype(str)
        )

        cleaned["item_id"] = (
            cleaned.item_id.astype(str)
        )

        user_ids = sorted(
            cleaned.user_id.unique().tolist()
        )

        item_ids = sorted(
            cleaned.item_id.unique().tolist()
        )

        n_users, n_items = (
            len(user_ids),
            len(item_ids),
        )

        if (
            n_users > config.max_train_users
            or n_items > config.max_train_items
            or len(cleaned) > config.max_matrix_nnz
        ):
            raise ValueError(
                "ALS training data exceed resource bounds; "
                "use load_als_pairs()"
            )

        estimated_mb = (
            (n_users + n_items)
            * config.factors
            * 4 / 1e6
        )

        if (
            estimated_mb
            > config.max_factor_memory_mb
        ):
            raise ValueError(
                f"ALS factor storage estimate "
                f"{estimated_mb:.1f} MB exceeds the configured budget"
            )

        users = {
            user: idx
            for idx, user in enumerate(user_ids)
        }

        items = {
            item: idx
            for idx, item in enumerate(item_ids)
        }

        X = csr_matrix(
            (
                np.full(
                    len(cleaned),
                    config.alpha,
                    dtype=np.float32,
                ),
                (
                    cleaned.user_id.map(users).to_numpy(),
                    cleaned.item_id.map(items).to_numpy(),
                ),
            ),
            shape=(n_users, n_items),
            dtype=np.float32,
        )

        X.sum_duplicates()

        model = AlternatingLeastSquares(
            factors=config.factors,
            regularization=config.regularization,
            iterations=config.iterations,
            random_state=config.seed,
            num_threads=config.num_threads,
        )

        model.fit(X, show_progress=False)

        stats = {
            "selected_train_users": n_users,
            "selected_train_items": n_items,
            "selected_positive_pairs": int(X.nnz),
            "estimated_factor_storage_mb": estimated_mb,
            "selection": (
                "support-filtered and user-capped training-only sample"
            ),
        }

        return cls(
            model,
            item_ids,
            config,
            stats,
        )

    def recommend(
        self,
        pre_window_positive_items: set[str],
        seen: set[str],
        n: int,
    ) -> list[tuple[str, float]]:
        """They infer a user vector from available seeds without updating item factors."""
        seed = sorted({
            self.positions[item]
            for item in pre_window_positive_items
            if item in self.positions
        })

        if not seed or n < 1:
            return []

        Y = self.factors[seed]

        # They solve the implicit confidence-weighted least-squares
        # fold-in problem against frozen item factors.
        # Only historical seeds enter A/b.
        A = (
            self._yty
            + (self.config.alpha - 1.0) * (Y.T @ Y)
            + self.config.regularization
            * np.eye(self.config.factors)
        )

        b = self.config.alpha * Y.sum(axis=0)

        user_factor = np.linalg.solve(A, b)
        scores = self.factors @ user_factor

        for item in seen:
            pos = self.positions.get(item)

            if pos is not None:
                scores[pos] = -np.inf

        # They use stable sorting over a lexicographically
        # ordered catalog.
        ordered = np.argsort(
            -scores,
            kind="stable",
        )

        return [
            (
                self.item_ids[i],
                float(scores[i]),
            )
            for i in ordered
            if np.isfinite(scores[i])
        ][:n]

    def save(self, directory: Path) -> None:
        """They store optional ALS factors separately from the immutable Baseline v1."""
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model.save(
            str(directory / "model.npz")
        )

        (
            directory / "index.json"
        ).write_text(
            json.dumps(
                {
                    "item_ids": self.item_ids,
                    "config": asdict(self.config),
                    "statistics": self.stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
