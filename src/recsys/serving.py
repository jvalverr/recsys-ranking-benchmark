"""Build and verify self-contained, read-only inference bundles.

They package historical user profiles, fitted retrieval indexes and rankers without
including held-out labels, raw events, or statistical evaluation files.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
import hashlib
from importlib.metadata import version
import json
import os
import shutil
import sqlite3
import tempfile
import tomllib

import numpy as np
import pandas as pd

from recsys.features import FEATURES
from recsys.inference import InferenceEngine, HistoryStore, METHODS
from recsys.ranking import RankingModels
from recsys.retrieval import RetrievalIndex

DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")
RETRIEVAL_FILES = ("catalog.json", "neighbors.npz", "index.json", "fit_manifest.json")
RANKING_FILES = (
    "logistic.joblib", "lightgbm_classifier.joblib", "lambdamart.joblib",
    "models.json", "fit_summary.json",
)


class BundleError(RuntimeError):
    """They fail closed when model provenance or package integrity is uncertain."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _timestamp(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    stamp = pd.Timestamp(value)
    return (stamp.tz_localize("UTC") if stamp.tzinfo is None else
            stamp.tz_convert("UTC")).isoformat()


def _positive_sql(dataset: str, stage3: dict) -> str:
    """They mirror Stage 03 relevance policies in training-history snapshots."""
    if dataset == "retailrocket":
        policy = stage3["feedback_policy"]
        if policy == "any_event":
            return "event_type IN ('view','addtocart','transaction')"
        if policy == "transaction_only":
            return "event_type = 'transaction'"
        raise BundleError(f"Unknown RetailRocket feedback policy: {policy}")

    threshold = float(stage3["configuration"]["rating_positive_threshold"])
    if not np.isfinite(threshold):
        raise BundleError("Non-finite rating relevance threshold")
    if stage3["feedback_policy"] != "explicit_rating_ge_4" and not str(
        stage3["feedback_policy"]
    ).startswith("explicit_rating_ge_"):
        raise BundleError("Unexpected explicit-feedback relevance policy")
    return f"event_type = 'rating' AND CAST(event_value AS DOUBLE) >= {threshold:.12g}"


def create_history_snapshot(
    *, dataset: str, source_events: Path, training: Path,
    stage3: dict, cutoff_utc: str, target: Path,
) -> dict:
    """They aggregate only pre-cutoff events into indexed SQLite tables.

    DuckDB streams user-item aggregates into SQLite; it never materializes
    the full user history in a Python object or bundles the validation window.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError("Building bundles requires DuckDB; API runtime does not") from exc

    cutoff = pd.Timestamp(cutoff_utc)
    if cutoff.tzinfo is None:
        raise BundleError("Cutoff must include timezone")
    cutoff = cutoff.tz_convert("UTC")
    condition = _positive_sql(dataset, stage3)

    target.parent.mkdir(parents=True, exist_ok=True)
    con_sqlite = sqlite3.connect(str(target))
    try:
        con_sqlite.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE user_items (
                user_id TEXT NOT NULL,
                item_id TEXT NOT NULL,
                positive INTEGER NOT NULL CHECK(positive IN (0,1)),
                PRIMARY KEY(user_id, item_id)
            ) WITHOUT ROWID;
            CREATE TABLE user_stats (
                user_id TEXT PRIMARY KEY,
                last_event_utc TEXT NOT NULL,
                last_positive_utc TEXT
            ) WITHOUT ROWID;
            CREATE TABLE item_last_positive (
                item_id TEXT PRIMARY KEY,
                last_positive_utc TEXT NOT NULL
            ) WITHOUT ROWID;
        """)
        with duckdb.connect(":memory:") as db:
            db.execute("SET TimeZone='UTC'")

            # They check the source schema explicitly before building a bundle.
            columns = {
                row[0] for row in db.execute(
                    "DESCRIBE SELECT * FROM read_parquet(?)", [str(source_events)]
                ).fetchall()
            }
            required = {"user_id", "item_id", "timestamp", "event_type", "event_value"}
            if not required.issubset(columns):
                raise BundleError(f"Canonical event columns missing: {sorted(required - columns)}")

            # They aggregate repeated user-item observations to binary positive support.
            query = f"""
                SELECT CAST(user_id AS VARCHAR) AS user_id,
                       CAST(item_id AS VARCHAR) AS item_id,
                       MAX(CASE WHEN ({condition}) THEN 1 ELSE 0 END) AS positive
                FROM read_parquet(?)
                WHERE timestamp < ? AND timestamp IS NOT NULL
                  AND user_id IS NOT NULL AND item_id IS NOT NULL
                GROUP BY 1,2
            """
            cursor = db.execute(query, [str(source_events), cutoff.to_pydatetime()])
            while True:
                batch = cursor.fetchmany(10000)
                if not batch:
                    break
                con_sqlite.executemany(
                    "INSERT INTO user_items(user_id,item_id,positive) VALUES (?,?,?)",
                    [(str(u), str(i), int(p)) for u, i, p in batch],
                )
            con_sqlite.commit()

            # They compute user recency from raw historical observations, matching Stage 05.
            query = f"""
                SELECT CAST(user_id AS VARCHAR) AS user_id,
                       MAX(timestamp) AS last_event,
                       MAX(CASE WHEN ({condition}) THEN timestamp ELSE NULL END)
                           AS last_positive
                FROM read_parquet(?)
                WHERE timestamp < ? AND timestamp IS NOT NULL AND user_id IS NOT NULL
                GROUP BY 1
            """
            cursor = db.execute(query, [str(source_events), cutoff.to_pydatetime()])
            while True:
                batch = cursor.fetchmany(10000)
                if not batch:
                    break
                con_sqlite.executemany(
                    "INSERT INTO user_stats(user_id,last_event_utc,last_positive_utc) "
                    "VALUES (?,?,?)",
                    [(str(u), _timestamp(last), _timestamp(pos)) for u, last, pos in batch],
                )
            con_sqlite.commit()

            # Item recency deliberately uses the filtered Stage 03 training partition.
            cursor = db.execute(
                """SELECT CAST(item_id AS VARCHAR), MAX(timestamp)
                   FROM read_parquet(?) WHERE relevance_label=1 GROUP BY 1""",
                [str(training)],
            )
            while True:
                batch = cursor.fetchmany(10000)
                if not batch:
                    break
                if any(
                    pd.Timestamp(last).tz_localize("UTC") >= cutoff
                    if pd.Timestamp(last).tzinfo is None
                    else pd.Timestamp(last).tz_convert("UTC") >= cutoff
                    for _, last in batch
                ):
                    raise BundleError("A post-cutoff positive item event reached the serving snapshot")
                con_sqlite.executemany(
                    "INSERT INTO item_last_positive(item_id,last_positive_utc) VALUES (?,?)",
                    [(str(i), _timestamp(last)) for i, last in batch],
                )
            con_sqlite.commit()

        integrity = con_sqlite.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            raise BundleError(f"Snapshot integrity check failed: {integrity}")
        return {
            "users": con_sqlite.execute("SELECT COUNT(*) FROM user_stats").fetchone()[0],
            "user_item_pairs": con_sqlite.execute("SELECT COUNT(*) FROM user_items").fetchone()[0],
            "positive_items_with_recency": con_sqlite.execute(
                "SELECT COUNT(*) FROM item_last_positive"
            ).fetchone()[0],
        }
    finally:
        con_sqlite.close()


def _require_source_provenance(root: Path, dataset: str) -> tuple[dict, dict, dict]:
    """They reject stale Stage 03–05 artifacts before creating a serving release."""
    data = root / "data" / "processed" / dataset
    index_path = root / "artifacts" / "retrieval" / dataset
    ranking_path = root / "artifacts" / "ranking" / dataset
    stage3_file = data / "modeling" / "manifest.json"
    stage3 = _json(stage3_file)
    stage4 = _json(index_path / "fit_manifest.json")
    stage5 = _json(ranking_path / "fit_summary.json")
    specs = _json(ranking_path / "models.json")
    if any(x.get("dataset") != dataset for x in (stage3, stage4, stage5)):
        raise BundleError("Stage 03–05 manifests refer to different datasets")
    if tuple(specs["features"]) != tuple(FEATURES):
        raise BundleError("Saved model feature schema does not match current Stage 05")

    checked = [
        (stage4["source_train_sha256"], data / "modeling" / "train.parquet"),
        (stage4["source_modeling_manifest_sha256"], stage3_file),
        (stage5["stage03_manifest_sha256"], stage3_file),
        (stage5["source_event_sha256"], data / "events.parquet"),
        (stage5["stage04_neighbors_sha256"], index_path / "neighbors.npz"),
    ]
    if stage3.get("source", {}).get("sha256"):
        checked.append((stage3["source"]["sha256"], data / "events.parquet"))
    for expected, path in checked:
        if not path.is_file() or sha256_file(path) != expected:
            raise BundleError(f"Stale or missing source artifact: {path}")
    for filename in (*RETRIEVAL_FILES,):
        if not (index_path / filename).is_file():
            raise FileNotFoundError(index_path / filename)
    for filename in RANKING_FILES:
        if not (ranking_path / filename).is_file():
            raise FileNotFoundError(ranking_path / filename)
    return stage3, stage4, stage5


def build_bundle(root: Path, dataset: str, *, overwrite: bool = False) -> Path:
    """They generate one self-contained serving release without validation/test records."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    root = root.resolve()
    stage3, _, _ = _require_source_provenance(root, dataset)
    data = root / "data" / "processed" / dataset
    cutoff = stage3["temporal_windows"]["train_end_utc"]
    destination = root / "artifacts" / "serving" / dataset
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Serving bundle already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".serving-", dir=destination.parent) as tmp:
        staging = Path(tmp) / dataset
        (staging / "index").mkdir(parents=True)
        (staging / "ranking").mkdir(parents=True)
        for filename in RETRIEVAL_FILES:
            shutil.copy2(root / "artifacts" / "retrieval" / dataset / filename,
                         staging / "index" / filename)
        for filename in RANKING_FILES:
            shutil.copy2(root / "artifacts" / "ranking" / dataset / filename,
                         staging / "ranking" / filename)

        stats = create_history_snapshot(
            dataset=dataset,
            source_events=data / "events.parquet",
            training=data / "modeling" / "train.parquet",
            stage3=stage3,
            cutoff_utc=cutoff,
            target=staging / "snapshot.sqlite",
        )
        relative_paths = (
            "snapshot.sqlite",
            *(f"index/{name}" for name in RETRIEVAL_FILES),
            *(f"ranking/{name}" for name in RANKING_FILES),
        )
        manifest = {
            "schema_version": 1,
            "dataset": dataset,
            "cutoff_utc": pd.Timestamp(cutoff).isoformat(),
            "feedback_policy": stage3["feedback_policy"],
            "feature_schema": list(FEATURES),
            "candidate_policy": "same Stage 04 generate_candidates + Stage 05 feature ordering",
            "available_models": list(METHODS),
            "snapshot_statistics": stats,
            "model_library_versions": {
                "scikit-learn": version("scikit-learn"),
                "lightgbm": version("lightgbm"),
            },
            "files_sha256": {
                name: sha256_file(staging / name)
                for name in relative_paths
            },
            "limitations": [
                "Frozen pre-validation snapshot: not a live feature store or online-updating model",
                "Bundle stores historical user-item information; do not commit or publish it",
                "Only training-known item IDs can be returned by candidate generation",
            ],
        }
        (staging / "bundle.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(staging), str(destination))
    return destination


@dataclass(frozen=True)
class ServingSettings:
    """They declare the offline serving policy without using evaluation labels."""
    bundle_root: Path
    candidate_budget: int
    max_top_k: int
    default_models: dict[str, str]
    require_bundle: bool

    @classmethod
    def from_toml(cls, path: Path) -> "ServingSettings":
        with path.open("rb") as stream:
            doc = tomllib.load(stream)
        section = doc.get("serving", {})
        root = Path(os.getenv("RECSYS_BUNDLE_ROOT", section.get("bundle_root", "artifacts/serving")))
        if not root.is_absolute():
            root = (path.resolve().parent.parent / root).resolve()
        defaults = doc.get("default_models", {})
        if set(defaults) - set(DATASETS) or set(defaults.values()) - set(METHODS):
            raise ValueError("Invalid default model configuration")
        budget = int(section.get("candidate_budget", 200))
        limit = int(section.get("max_top_k", 50))
        if not 1 <= limit <= budget <= 500:
            raise ValueError("Require 1 <= max_top_k <= candidate_budget <= 500")
        return cls(root, budget, limit, defaults,
                   bool(section.get("require_bundle", True)))


class ModelRegistry:
    """They verify bundle checksums before deserializing trusted model files."""

    def __init__(self, settings: ServingSettings):
        self.settings = settings
        self.engines: dict[str, InferenceEngine] = {}
        self.metadata: dict[str, dict] = {}
        for dataset in DATASETS:
            folder = settings.bundle_root / dataset
            if not folder.exists():
                continue
            spec = _json(folder / "bundle.json")
            if spec.get("schema_version") != 1 or spec.get("dataset") != dataset:
                raise BundleError(f"Invalid serving manifest for {dataset}")
            if tuple(spec.get("feature_schema", ())) != tuple(FEATURES):
                raise BundleError(f"Stage 05 feature schema mismatch for {dataset}")
            required_files = {
                "snapshot.sqlite",
                *(f"index/{name}" for name in RETRIEVAL_FILES),
                *(f"ranking/{name}" for name in RANKING_FILES),
            }
            if set(spec.get("files_sha256", {})) != required_files:
                raise BundleError(f"Bundle manifest file list is incomplete for {dataset}")
            for rel, expected in spec["files_sha256"].items():
                path = folder / rel
                if not path.is_file() or sha256_file(path) != expected:
                    raise BundleError(f"Bundle integrity failure for {dataset}/{rel}")
            if not spec.get("files_sha256"):
                raise BundleError(f"Missing bundle checksums for {dataset}")

            # Model pickle compatibility is not guaranteed across library versions.
            for package in ("scikit-learn", "lightgbm"):
                expected = spec.get("model_library_versions", {}).get(package)
                if expected is None or version(package) != expected:
                    raise BundleError(
                        f"Model dependency mismatch for {dataset}: {package} "
                        f"requires version {expected}, found {version(package)}. "
                        "Rebuild the runtime with requirements-serving-lock.txt."
                    )
            # Joblib/pickle deserialization is restricted to these trusted local artifacts.
            index = RetrievalIndex.load(folder / "index")
            models = RankingModels.load(folder / "ranking")
            if settings.candidate_budget != models.config.max_candidates:
                raise BundleError(
                    f"Serving budget must equal Stage 05 training candidate depth for {dataset}"
                )
            if models.config.top_k != index.config.final_k:
                raise BundleError(f"Ranking and retrieval K do not match for {dataset}")
            self.engines[dataset] = InferenceEngine(
                dataset=dataset,
                cutoff_utc=spec["cutoff_utc"],
                index=index, models=models,
                history=HistoryStore(folder / "snapshot.sqlite"),
                feature_names=tuple(spec["feature_schema"]),
                candidate_budget=settings.candidate_budget,
            )
            self.metadata[dataset] = {
                "dataset": dataset, "cutoff_utc": spec["cutoff_utc"],
                "catalog_items": len(index.item_ids),
                "history_users": spec["snapshot_statistics"]["users"],
                "methods": list(METHODS),
                "default_model": settings.default_models.get(dataset, "rrf"),
                "candidate_budget": settings.candidate_budget,
            }
        if settings.require_bundle and not self.engines:
            raise BundleError(
                f"No serving bundles found under {settings.bundle_root}. "
                "Run scripts.build_serving_bundle first."
            )

    def get(self, dataset: str) -> InferenceEngine:
        if dataset not in self.engines:
            raise KeyError(f"No deployed model bundle for dataset {dataset}")
        return self.engines[dataset]


class ServingMetrics:
    """They maintain aggregate process-local counters, without storing user identifiers."""

    def __init__(self):
        self._lock = Lock()
        self._recent_ms = deque(maxlen=512)
        self.requests = 0
        self.errors = 0
        self.fallbacks = 0

    def record(self, *, elapsed_ms: float, success: bool, fallback: bool = False):
        with self._lock:
            self.requests += 1
            self.errors += int(not success)
            self.fallbacks += int(fallback)
            self._recent_ms.append(float(elapsed_ms))

    def snapshot(self) -> dict:
        with self._lock:
            sample = list(self._recent_ms)
            return {
                "requests_total": self.requests,
                "errors_total": self.errors,
                "fallback_requests": self.fallbacks,
                "recent_requests": len(sample),
                "request_p50_ms": (float(np.percentile(sample, 50)) if sample else None),
                "request_p95_ms": (float(np.percentile(sample, 95)) if sample else None),
                "scope": "process-local in-process recommendation calls; excludes HTTP/network",
            }
