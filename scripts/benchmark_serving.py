"""Benchmark actual Docker HTTP serving: round-trip latency, throughput, memory, fallback.

This script NEVER reads validation/test labels. It samples only training-cutoff SQLite
profiles and sends real requests to the FastAPI container on localhost.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import subprocess
from threading import Event, Thread
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np

DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")
UNKNOWN = "__stage09_load_test_unknown_user__"
MEMORY_PROGRAM = (
    "from pathlib import Path; "
    "p=Path('/sys/fs/cgroup/memory.current'); "
    "q=Path('/sys/fs/cgroup/memory/memory.usage_in_bytes'); "
    "f=p if p.exists() else q; "
    "print('cgroup_bytes|' + f.read_text().strip() if f.exists() "
    "else 'unavailable|0')"
)


def percentile(values: list[float], p: float) -> float | None:
    """They report quantiles only for actual observed samples."""
    return float(np.percentile(values, p)) if values else None


def historical_user_ids(snapshot: Path, limit: int = 60) -> list[str]:
    """They sample known, positive-history users from the training-only snapshot."""
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    with sqlite3.connect(f"file:{snapshot.resolve()}?mode=ro", uri=True) as db:
        result = db.execute("""
            SELECT user_id FROM user_items WHERE positive = 1
            GROUP BY user_id HAVING COUNT(*) >= 3
            ORDER BY COUNT(*) DESC, user_id LIMIT ?
        """, (limit,)).fetchall()
        existing_cold = db.execute("SELECT 1 FROM user_stats WHERE user_id=?", (UNKNOWN,)).fetchone()
    if existing_cold:
        raise ValueError("Synthetic cold user unexpectedly exists in the bundle")
    if not result:
        raise ValueError(f"No known users found in {snapshot}")
    return [str(row[0]) for row in result]


def request(base: str, payload: dict) -> dict:
    """They time the complete localhost HTTP exchange, including client overhead."""
    headers = {"Content-Type": "application/json"}
    if os.getenv("RECSYS_API_KEY"):
        headers["X-API-Key"] = os.environ["RECSYS_API_KEY"]
    req = Request(base.rstrip("/") + "/recommend",
                  data=json.dumps(payload).encode("utf-8"),
                  headers=headers, method="POST")
    started = perf_counter()
    profile = "cold" if payload["user_id"] == UNKNOWN else "historical"
    try:
        with urlopen(req, timeout=30) as response:
            status = response.status
            body = json.load(response)
    except HTTPError as exc:
        return {"ok": False, "status": exc.code, "elapsed_ms": (perf_counter()-started)*1000,
                "fallback": False, "in_process_ms": None, "profile": profile}
    except (URLError, TimeoutError, ValueError, OSError):
        return {"ok": False, "status": 0, "elapsed_ms": (perf_counter()-started)*1000,
                "fallback": False, "in_process_ms": None, "profile": profile}
    elapsed = (perf_counter() - started) * 1000
    recs = body.get("recommendations", [])
    valid = (status == 200 and body.get("dataset") == payload["dataset"] and
             body.get("model") == payload["model"] and
             len({x.get("item_id") for x in recs}) == len(recs) and
             all(x.get("rank") == rank for rank, x in enumerate(recs, 1)) and
             all(math.isfinite(float(x.get("score", float("nan")))) for x in recs) and
             bool(recs) and len(recs) <= payload["top_k"] and
             bool(body.get("user_known")) == (payload["user_id"] != UNKNOWN))
    return {"ok": valid, "status": status, "elapsed_ms": elapsed,
            "fallback": bool(body.get("fallback_reason")), "profile": profile,
            "in_process_ms": body.get("timing_ms", {}).get("in_process_total")}


class ContainerMemory:
    """They sample Docker cgroup memory while client requests are in flight."""

    def __init__(self, interval_seconds: float = .5):
        self.interval = interval_seconds
        self.stop_signal = Event()
        self.measurements: list[int] = []
        self.scope = "docker_cgroup_memory_including_cache"
        self._thread: Thread | None = None

    def sample(self) -> None:
        try:
            proc = subprocess.run(
                ["docker", "compose", "exec", "-T", "recsys-api", "python", "-c", MEMORY_PROGRAM],
                capture_output=True, text=True, timeout=12, check=True,
            )
            label, number = proc.stdout.strip().rsplit("|", 1)
            if label == "cgroup_bytes":
                self.measurements.append(int(number))
        except (subprocess.SubprocessError, ValueError, FileNotFoundError):
            pass

    def start(self) -> None:
        self.sample()  # They record a baseline even if the load completes quickly.
        self.stop_signal.clear()
        self._thread = Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self.stop_signal.wait(self.interval):
            self.sample()

    def finish(self) -> dict:
        self.stop_signal.set()
        if self._thread:
            self._thread.join(timeout=15)
        self.sample()
        if not self.measurements:
            return {"scope": self.scope, "memory_available": False,
                    "baseline_mb": None, "peak_sampled_mb": None}
        return {"scope": self.scope, "memory_available": True,
                "baseline_mb": self.measurements[0] / 1e6,
                "peak_sampled_mb": max(self.measurements) / 1e6,
                "samples": len(self.measurements)}


def make_payloads(dataset: str, method: str, users: list[str], count: int,
                  seed: int, cold_fraction: float, k: int) -> list[dict]:
    """They mix known and cold-start users without consulting held-out outcomes."""
    rng = random.Random(seed)
    flags = [i < round(count * cold_fraction) for i in range(count)]
    rng.shuffle(flags)
    return [{"dataset": dataset, "user_id": UNKNOWN if cold else rng.choice(users),
             "model": method, "top_k": k} for cold in flags]


def run_group(base: str, payloads: list[dict], workers: int, warmups: int) -> dict:
    """They perform warmups, then measure HTTP concurrency at a fixed query mix."""
    for payload in payloads[:warmups]:
        result = request(base, payload)
        if not result["ok"]:
            raise RuntimeError("Warmup request failed before benchmark")
    monitor = ContainerMemory()
    monitor.start()
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(request, base, p) for p in payloads]
        records = [future.result() for future in as_completed(futures)]
    seconds = perf_counter() - started
    memory = monitor.finish()
    success = [r for r in records if r["ok"]]
    latency = [r["elapsed_ms"] for r in success]
    process = [float(r["in_process_ms"]) for r in success if r["in_process_ms"] is not None]
    return {
        "requests": len(records), "successful": len(success),
        "errors": len(records) - len(success),
        "error_rate": (len(records) - len(success)) / len(records),
        "concurrency": workers, "elapsed_seconds": seconds,
        "throughput_rps": len(success) / seconds if seconds > 0 else None,
        "client_http_latency_ms": {f"p{p}": percentile(latency, p) for p in (50, 95, 99)},
        "service_in_process_ms": {f"p{p}": percentile(process, p) for p in (50, 95)},
        "fallback_rate": sum(r["fallback"] for r in success) / len(success) if success else None,
        "by_profile": {kind: {
            "requests": sum(r["profile"] == kind for r in records),
            "successful": sum(r["profile"] == kind and r["ok"] for r in records),
            "http_p95_ms": percentile([r["elapsed_ms"] for r in success
                                      if r["profile"] == kind], 95),
            "fallback_rate": (sum(r["fallback"] for r in success if r["profile"] == kind) /
                              sum(r["profile"] == kind for r in success))
                              if any(r["profile"] == kind for r in success) else None,
        } for kind in ("cold", "historical")},
        "memory": memory,
        "scope": "localhost round-trip incl HTTP, JSON, client overhead; urllib may reconnect",
    }


def markdown_report(report: dict) -> str:
    lines = [
        "# Docker HTTP load and robustness benchmark", "",
        "A reproducible localhost benchmark of the **frozen Stage 08 service**.",
        "It uses only training-cutoff SQLite histories; no test labels are accessed.", "",
        "| Dataset | Model | Concurrency | Success | Error % | HTTP P50 (ms) | HTTP P95 (ms) | HTTP P99 (ms) | Throughput (req/s) | Sampled memory peak (MB) |",
        "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for row in report["results"]:
        stat, latency, mem = row["measurements"], row["measurements"]["client_http_latency_ms"], row["measurements"]["memory"]
        def fmt(v):
            return "n/a" if v is None else f"{v:.2f}"
        lines.append(
            f"| {row['dataset']} | {row['method']} | {stat['concurrency']} | "
            f"{stat['successful']}/{stat['requests']} | {stat['error_rate']:.2%} | "
            f"{fmt(latency['p50'])} | {fmt(latency['p95'])} | {fmt(latency['p99'])} | "
            f"{fmt(stat['throughput_rps'])} | {fmt(mem['peak_sampled_mb'])} |"
        )
    lines.extend([
        "", "## Measurement contract", "",
        "- Client HTTP latency is end-to-end for one localhost request, including HTTP and serialization.",
        "- A Python `urllib` client is used; connection reuse is not guaranteed.",
        "- P95/P99 describe the specified number of samples, not an availability SLA.",
        "- Throughput is the number of successful requests divided by wall-clock elapsed time.",
        "- Memory measurements sample container cgroup memory, including cache; peaks can be missed between samples.",
        "- Cold-start and historical-user requests are mixed deterministically; fallback rates are workload-dependent.",
        "- Load testing is separate from one-time final-test model evaluation; this benchmark never opens test labels.",
        "- These localhost measurements must not be advertised as internet-facing production SLOs.",
        "", "[Back to the serving report](README.md)", "",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--requests-per-dataset", type=int, default=200)
    p.add_argument("--concurrency", default="1,4,8")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--cold-fraction", type=float, default=.25)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", choices=("selected", "all"), default="selected")
    args = p.parse_args()
    if urlsplit(args.url).hostname not in ("127.0.0.1", "localhost", "::1"):
        p.error("Load tests are restricted to a local API")
    concurrency = tuple(int(x) for x in args.concurrency.split(","))
    if not concurrency or any(x < 1 or x > 32 for x in concurrency):
        p.error("Concurrency must be between 1 and 32")
    if args.requests_per_dataset < 30 or args.warmup < 0 or args.top_k not in range(1, 51):
        p.error("Require >=30 requests/dataset, nonnegative warmup and 1<=K<=50")
    if not 0 <= args.cold_fraction <= 1:
        p.error("Cold fraction must be within [0,1]")
    root = args.project_root.resolve()
    lock = json.loads((root / "reports/final/selection.lock.json").read_text(encoding="utf-8"))
    from recsys.final_protocol import verify_lock
    verify_lock(root, lock, tagged=False)
    results = []
    for dataset in DATASETS:
        method_list = (
            (lock["choices"][dataset]["method"],)
            if args.models == "selected"
            else ("rrf", "logistic", "lightgbm_classifier", "lambdamart")
        )
        users = historical_user_ids(root / f"artifacts/serving/{dataset}/snapshot.sqlite")
        for method in method_list:
            payloads = make_payloads(dataset, method, users, args.requests_per_dataset,
                                     args.seed, args.cold_fraction, args.top_k)
            for workers in concurrency:
                measured = run_group(args.url, payloads, workers, args.warmup)
                print(f"{dataset:20} {method:20} concurrency={workers:2} "
                      f"success={measured['successful']}/{measured['requests']} "
                      f"p95={measured['client_http_latency_ms']['p95']} "
                      f"rps={measured['throughput_rps']:.2f}")
                results.append({"dataset": dataset, "method": method, "measurements": measured})
    report = {
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "local_api": args.url,
        "requests_per_dataset_per_concurrency": args.requests_per_dataset,
        "cold_fraction": args.cold_fraction, "top_k": args.top_k,
        "seed": args.seed, "model_policy": args.models, "results": results,
        "held_out_labels_accessed": False,
    }
    folder = root / "reports/serving"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "load_test.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (folder / "load_test.md").write_text(markdown_report(report), encoding="utf-8")
    if any(r["measurements"]["errors"] for r in results):
        raise SystemExit("Load experiment reported HTTP/model failures; inspect load_test.json")
    print("LOAD BENCHMARK COMPLETE; per-user identities not published")


if __name__ == "__main__":
    main()
