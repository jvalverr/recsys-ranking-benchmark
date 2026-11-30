"""Fit and evaluate pointwise and groupwise ranking models on identical candidate sets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
import json
import tomllib

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from recsys.candidates import ranking_metrics
from recsys.features import FEATURES, QueryBatch


@dataclass(frozen=True)
class RankingConfig:
    """They make sampling, model complexity and the evaluation cutoff explicit."""

    inner_history_fraction: float = 0.80

    max_train_users: int = 2000
    max_eval_users: int = 1000
    max_candidates: int = 200

    top_k: int = 10
    min_informative_groups: int = 10

    n_estimators: int = 160
    learning_rate: float = 0.05
    num_leaves: int = 15
    min_child_samples: int = 10

    n_jobs: int = 4
    seed: int = 42

    def __post_init__(self):

        if not 0.0 < self.inner_history_fraction < 1.0:
            raise ValueError(
                "inner_history_fraction must be between zero and one"
            )

        for name in (
            "max_train_users",
            "max_eval_users",
            "max_candidates",
            "top_k",
            "min_informative_groups",
            "n_estimators",
            "num_leaves",
            "min_child_samples",
            "n_jobs",
        ):
            if (
                not isinstance(
                    getattr(self, name),
                    int,
                )
                or getattr(self, name) < 1
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        if (
            self.top_k > self.max_candidates
            or not 0 < self.learning_rate <= 1
        ):
            raise ValueError(
                "Invalid ranking cutoff or learning rate"
            )





def load_ranking_config(
    path: Path,
) -> RankingConfig:
    """They reject silently ignored configuration typos."""

    with Path(path).open("rb") as handle:
        settings = tomllib.load(
            handle
        ).get("ranking", {})

    unknown = set(settings) - {
        f.name for f in fields(RankingConfig)
    }

    if unknown:
        raise ValueError(
            f"Unknown ranking configuration keys: {sorted(unknown)}"
        )

    return RankingConfig(**settings)





def informative_training_groups(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """They retain only query groups with learnable positive-versus-proxy-negative pairs."""

    if frame.empty:
        raise ValueError(
            "No retrieved candidates are available for training"
        )

    counts = (
        frame.groupby("user_id")["label"]
        .agg(["sum", "count"])
    )

    informative_ids = counts.index[
        (counts["sum"] > 0)
        & (counts["sum"] < counts["count"])
    ]

    selected = frame.loc[
        frame["user_id"].isin(
            informative_ids
        )
    ].copy()

    # They keep each user's candidate rows contiguous so
    # the LambdaMART group vector matches the feature matrix.
    selected = (
        selected.sort_values(
            [
                "user_id",
                "retrieval_rank",
                "item_id",
            ],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    group = (
        selected.groupby(
            "user_id",
            sort=False,
        )
        .size()
        .to_numpy(dtype=np.int32)
    )

    if (
        group.sum() != len(selected)
        or selected.empty
    ):
        raise ValueError(
            "No informative ranking groups remain"
        )

    stats = {
        "candidate_groups": int(
            len(counts)
        ),
        "informative_groups": int(
            len(group)
        ),
        "excluded_groups": int(
            len(counts) - len(group)
        ),
        "train_candidates": int(
            len(selected)
        ),
        "positive_candidates": int(
            selected["label"].sum()
        ),
        "proxy_negative_candidates": int(
            len(selected)
            - selected["label"].sum()
        ),
    }

    return selected, group, stats






@dataclass
class RankingModels:
    """They apply a fixed ordered feature schema across training and inference."""

    estimators: dict
    config: RankingConfig

    @classmethod
    def fit(
        cls,
        candidate_frame: pd.DataFrame,
        config: RankingConfig,
    ) -> tuple["RankingModels", dict]:
        """They fit each model on the same candidate features and labels."""

        selected, groups, stats = (
            informative_training_groups(
                candidate_frame
            )
        )

        if (
            len(groups)
            < config.min_informative_groups
        ):
            raise ValueError(
                f"Only {len(groups)} informative groups; "
                f"require {config.min_informative_groups}. "
                "Increase the training query sample "
                "or revise retrieval coverage."
            )

        X = selected[
            list(FEATURES)
        ].astype("float64")

        y = (
            selected["label"]
            .astype(int)
            .to_numpy()
        )

        if (
            not np.isfinite(X.to_numpy()).all()
            or set(np.unique(y)) != {0, 1}
        ):
            raise ValueError(
                "Training features must be finite "
                "and include both label classes"
            )

        # They scale numerical features for the linear
        # baseline using training data only.
        logistic = Pipeline([
            (
                "scale",
                StandardScaler(),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=600,
                    class_weight="balanced",
                    random_state=config.seed,
                ),
            ),
        ])

        logistic.fit(X, y)

        # They introduce nonlinear interactions through
        # gradient-boosted decision trees.
        classifier = lgb.LGBMClassifier(
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            num_leaves=config.num_leaves,
            min_child_samples=config.min_child_samples,
            class_weight="balanced",
            random_state=config.seed,
            n_jobs=config.n_jobs,
            verbosity=-1,
        )

        classifier.fit(X, y)

        # They provide group lengths for contiguous
        # candidates belonging to the same user.
        # The ranking objective focuses on top-K ordering.
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            label_gain=[0, 1],
            lambdarank_truncation_level=(
                config.top_k + 3
            ),
            n_estimators=config.n_estimators,
            learning_rate=config.learning_rate,
            num_leaves=config.num_leaves,
            min_child_samples=config.min_child_samples,
            random_state=config.seed,
            n_jobs=config.n_jobs,
            verbosity=-1,
        )

        ranker.fit(
            X,
            y,
            group=groups,
        )

        return (
            cls(
                {
                    "logistic": logistic,
                    "lightgbm_classifier": classifier,
                    "lambdamart": ranker,
                },
                config,
            ),
            stats,
        )

    def scores(
        self,
        frame: pd.DataFrame,
    ) -> pd.DataFrame:
        """They score candidates without consulting held-out labels or identifiers as features."""

        X = frame[
            list(FEATURES)
        ].astype("float64")

        if not np.isfinite(
            X.to_numpy()
        ).all():
            raise ValueError(
                "Features must be finite"
            )

        result = pd.DataFrame(
            index=frame.index
        )

        for name, estimator in (
            self.estimators.items()
        ):

            if name == "lambdamart":

                values = estimator.predict(X)

            else:

                values = (
                    estimator.predict_proba(X)[:, 1]
                )

            result[name] = np.asarray(
                values,
                dtype=float,
            )

        return result

    def save(
        self,
        directory: Path,
        training_stats: dict,
    ) -> None:
        """They persist only local trusted model artifacts and their fixed feature contract."""

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        for name, estimator in (
            self.estimators.items()
        ):

            joblib.dump(
                estimator,
                directory / f"{name}.joblib",
            )

        (
            directory / "models.json"
        ).write_text(
            json.dumps(
                {
                    "features": list(FEATURES),
                    "configuration": asdict(
                        self.config
                    ),
                    "training_statistics": (
                        training_stats
                    ),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        directory: Path,
    ) -> "RankingModels":
        """They load model files only when they originate from a trusted local run."""

        spec = json.loads(
            (
                directory / "models.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        if tuple(
            spec["features"]
        ) != FEATURES:
            raise ValueError(
                "Saved feature schema does not "
                "match the current implementation"
            )

        estimators = {
            name: joblib.load(
                directory / f"{name}.joblib"
            )
            for name in (
                "logistic",
                "lightgbm_classifier",
                "lambdamart",
            )
        }

        return cls(
            estimators,
            RankingConfig(
                **spec["configuration"]
            ),
        )








def evaluate_models(
    batch: QueryBatch,
    models: RankingModels,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """They include zero-candidate queries when calculating macro ranking metrics."""

    scores = (
        models.scores(batch.features)
        if not batch.features.empty
        else pd.DataFrame()
    )

    scored = batch.features[
        [
            "user_id",
            "item_id",
            "retrieval_rank",
        ]
    ].copy()

    for model in models.estimators:

        scored[model] = (
            scores[model]
            if not scores.empty
            else pd.Series(dtype=float)
        )

    grouped = {
        user: frame
        for user, frame in scored.groupby(
            "user_id",
            sort=False,
        )
    }

    details = []

    for query in (
        batch.query_statistics.itertuples(
            index=False
        )
    ):

        user = str(query.user_id)
        relevant = batch.targets[user]

        frame = grouped.get(
            user,
            scored.iloc[:0],
        )

        row = {
            "user_id": user,
            "targets": int(query.targets),
            "candidates": int(query.candidates),
            "candidate_recall": float(
                query.candidate_recall
            ),
            "catalog_target_count": int(
                query.catalog_target_count
            ),
            "target_eligible_count": int(
                query.target_eligible_count
            ),
        }

        # They compare the original RRF ordering with
        # each learned ranking on identical candidate IDs.
        for model in (
            "rrf",
            *models.estimators,
        ):

            if model == "rrf":

                ordered = frame.sort_values(
                    [
                        "retrieval_rank",
                        "item_id",
                    ],
                    kind="mergesort",
                )

            else:

                ordered = frame.sort_values(
                    [
                        model,
                        "item_id",
                    ],
                    ascending=[
                        False,
                        True,
                    ],
                    kind="mergesort",
                )

            metrics = ranking_metrics(
                ordered["item_id"].tolist(),
                relevant,
                models.config.top_k,
            )

            for key, val in metrics.items():
                row[f"{model}_{key}"] = val

        details.append(row)

    per_query = pd.DataFrame(details)

    metrics = [
        name
        for name in per_query
        if name.startswith((
            "rrf_",
            "logistic_",
            "lightgbm_classifier_",
            "lambdamart_",
        ))
    ]

    report = {
        "selected_users": int(
            batch.selected_users
        ),
        "positive_target_user_population": int(
            batch.population_positive_users
        ),
        "users_with_candidates": int(
            (
                per_query["candidates"] > 0
            ).sum()
        ),
        "users_with_relevant_candidates": int(
            (
                per_query["candidate_recall"] > 0
            ).sum()
        ),
        "total_targets": int(
            per_query["targets"].sum()
        ),
        "targets_in_retrieval_catalog": int(
            per_query[
                "catalog_target_count"
            ].sum()
        ),
        "targets_retrievable_after_seen_policy": int(
            per_query[
                "target_eligible_count"
            ].sum()
        ),
        "candidate_recall_micro": float(
            (
                per_query["candidate_recall"]
                * per_query["targets"]
            ).sum()
            / per_query["targets"].sum()
        ),
        "ranking_metrics_macro": {
            key: float(
                per_query[key].mean()
            )
            for key in metrics
        },
        "note": (
            "Only observed-positive hits are treated "
            "as relevance; missing interactions are "
            "proxy negatives, not established dislikes."
        ),
    }

    # They publish scored candidate IDs without
    # future labels or label-source columns.
    return report, per_query, scored
