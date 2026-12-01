"""Select on validation; preflight; run ONE authorized final-test release.

Commands:
  python -m scripts.final_evaluation select
  python -m scripts.final_evaluation preflight
  python -m scripts.final_evaluation release --authorize I_AUTHORIZE_ONE_TIME_FINAL_TEST
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

from recsys.final_protocol import (
    DATASETS, LOCK_REL, TAG, evaluate_dataset, file_sha, load_test_targets,
    prepare_lock, read_config, utc_now, verify_lock, write_json_exclusive,
)


def load_registry(root: Path):
    """They reuse the verified Stage 08 models and frozen training-time histories."""
    from recsys.serving import ModelRegistry, ServingSettings
    settings = ServingSettings.from_toml(root / "configs/serving.toml")
    settings = replace(settings, bundle_root=root / "artifacts/serving", require_bundle=True)
    registry = ModelRegistry(settings)
    if set(registry.engines) != set(DATASETS):
        raise ValueError("The final evaluation requires all three serving bundles")
    return registry


def selection_report(lock: dict) -> str:
    lines = [
        "# Final model selection — Validation-only decision", "",
        "Selected before accessing any final-test target labels.", "",
        "| Dataset | Chosen method | Validation NDCG@10 | Decision |",
        "|:--|:--|--:|:--|",
    ]
    for dataset, choice in lock["choices"].items():
        lines.append(
            f"| {dataset} | {choice['method']} | "
            f"{choice['validation_ndcg_at_10']:.6f} | "
            f"{choice['selection_reason']} |"
        )
    lines += [
        "", "The candidates and all ranking models originate from the original",
        "training cutoff. Models are **not refitted** using validation interactions.",
        "Stage 07 ALS/recency variants remain exploratory and were not promoted.",
        "The single final-test release evaluates one preselected method per dataset.",
        "", "## Authorization sequence", "",
        "1. Run `python -m scripts.final_evaluation select` once.",
        "2. Run `python -m scripts.final_evaluation preflight` (no test labels read).",
        f"3. Commit the frozen selection and create Git tag `{TAG}`.",
        "4. Explicitly authorize the one-time release command.",
        "", "No final-test results exist in this document.", "",
    ]
    return "\n".join(lines)


def final_report(lock: dict, results: dict) -> str:
    lines = [
        "# Final held-out evaluation", "",
        "**Read-once release:** models, feature schema, retrieval index, user history",
        "cutoff, sampling method and metric definition were locked before test access.",
        "", "| Dataset | Selected model | Validation NDCG@10 | Test NDCG@10 | Test - Validation | Test 95% CI | Candidate Recall |",
        "|:--|:--|--:|--:|--:|:--|--:|",
    ]
    for dataset in DATASETS:
        row, choice = results[dataset], lock["choices"][dataset]
        m = row["metrics"]["ndcg"]
        lines.append(
            f"| {dataset} | {choice['method']} | {choice['validation_ndcg_at_10']:.6f} | "
            f"{m['mean']:.6f} | {row['validation_test_delta_ndcg']:+.6f} | "
            f"[{m['ci_low']:.6f}, {m['ci_high']:.6f}] | "
            f"{row['candidate_recall_micro']:.2%} |"
        )
    lines.extend([
        "", "The difference between validation and test is a **descriptive**",
        "generalization diagnostic. The cohorts contain independently sampled",
        "positive-target users; no paired validation–test significance is claimed.",
        "", "## Other test indicators", "",
        "| Dataset | Users | Recall@10 | MAP@10 | Observed Precision@10 | Catalog target coverage | User coverage | Fallback rate |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ])
    for dataset in DATASETS:
        r = results[dataset]
        lines.append(
            f"| {dataset} | {r['users']} | {r['metrics']['recall']['mean']:.6f} | "
            f"{r['metrics']['map']['mean']:.6f} | "
            f"{r['metrics']['observed_precision']['mean']:.6f} | "
            f"{r['target_catalog_coverage']:.2%} | {r['user_coverage']:.2%} | "
            f"{r['fallback_rate']:.2%} |"
        )
    lines.extend([
        "", "## Interpretation safeguards", "",
        "- The same Stage 03 training-cutoff snapshot and Stage 05 models serve every test request.",
        "- No validation-period history is added to the model or feature store.",
        "- Users are sampled deterministically only after final-test release authorization.",
        "- Observed-positive targets are incomplete relevance evidence; unobserved items are not confirmed negatives.",
        "- The 95% bootstrap intervals condition on one fitted model and the sampled test users.",
        "- Selection among alternatives is completed on validation. Only one method per dataset is tested.",
        "- Per-user evaluation files remain private under `data/processed/`.",
        "- This result must not be used to retune and report a second final test.",
        "", "## Provenance", "",
        f"Frozen selection: [`selection.lock.json`](selection.lock.json), Git tag `{TAG}`.",
        "Aggregate machine-readable results: [`final_results.json`](final_results.json).", "",
    ])
    return "\n".join(lines)


def do_select(root: Path) -> None:
    """They produce a write-once decision without importing or querying test data."""
    lock_path = root / LOCK_REL
    if lock_path.exists() or (root / "reports/final/test_attempt.json").exists():
        raise FileExistsError("The selection or final-test receipt already exists")
    lock = prepare_lock(root, root / "configs/final_evaluation.toml")
    registry = load_registry(root)
    for dataset, choice in lock["choices"].items():
        if registry.get(dataset).cutoff.isoformat() != choice["bundle_cutoff_utc"]:
            raise ValueError(f"Serving cutoff changed for {dataset}")
        if registry.get(dataset).candidate_budget != choice["candidate_budget"]:
            raise ValueError(f"Candidate depth differs from Stage 06 for {dataset}")
    write_json_exclusive(lock_path, lock)
    (root / "reports/final/validation_selection.md").write_text(
        selection_report(lock), encoding="utf-8"
    )
    print(selection_report(lock))
    print("SELECTED ON VALIDATION ONLY. Final test has NOT been accessed.")


def do_preflight(root: Path, *, tagged: bool = False) -> tuple[dict, object]:
    """They verify all executables and metadata without reading the test Parquet."""
    lock_path = root / LOCK_REL
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    verify_lock(root, lock, tagged=tagged)
    config = read_config(root / "configs/final_evaluation.toml")
    if config != lock["config"]:
        raise ValueError("Final evaluation settings changed after selection")
    registry = load_registry(root)
    for dataset in DATASETS:
        engine = registry.get(dataset)
        choice = lock["choices"][dataset]
        if engine.cutoff.isoformat() != choice["bundle_cutoff_utc"]:
            raise ValueError("Serving cutoff changed after selection")
        if engine.candidate_budget != choice["candidate_budget"]:
            raise ValueError("Serving candidate budget changed after selection")
        if choice["method"] not in ("rrf", *engine.models.estimators):
            raise ValueError("Locked model is unavailable")
    return lock, registry


def do_release(root: Path, authorization: str) -> None:
    if authorization != "I_AUTHORIZE_ONE_TIME_FINAL_TEST":
        raise PermissionError("Final-test release requires explicit literal authorization")
    lock, registry = do_preflight(root, tagged=True)
    attempt = root / "reports/final/test_attempt.json"
    result_path = root / "reports/final/final_results.json"
    if result_path.exists():
        raise FileExistsError("Final results are already published; no repeated evaluation")
    for dataset in DATASETS:
        if (root / f"data/processed/{dataset}/final_test").exists():
            raise FileExistsError(f"Final outputs already exist for {dataset}")

    # They create this exclusive receipt BEFORE the first label query.
    write_json_exclusive(attempt, {
        "started_utc": utc_now(), "selection_sha256": file_sha(root / LOCK_REL),
        "final_test_authorized": True,
        "one_attempt_only": True,
        "status": "attempt_started_irreversible",
    })
    results = {}
    test_hashes = {}
    with tempfile.TemporaryDirectory(prefix=".final-test-", dir=root / "data/processed") as tmp:
        staging = Path(tmp)
        for dataset in DATASETS:
            test_file = root / f"data/processed/{dataset}/modeling/test.parquet"
            test_hashes[dataset] = file_sha(test_file)  # Allowed only after receipt.
            targets = load_test_targets(test_file, lock["config"]["users_per_dataset"],
                                        lock["config"]["seed"])
            choice = lock["choices"][dataset]
            report, users = evaluate_dataset(
                registry.get(dataset), targets,
                {**lock["config"], "method": choice["method"]},
            )
            report["dataset"] = dataset
            report["validation_ndcg_at_10"] = choice["validation_ndcg_at_10"]
            report["validation_test_delta_ndcg"] = (
                report["metrics"]["ndcg"]["mean"] - choice["validation_ndcg_at_10"]
            )
            report["test_file_sha256"] = test_hashes[dataset]
            results[dataset] = report
            destination = staging / dataset
            destination.mkdir(parents=True)
            users.to_parquet(destination / "per_user_metrics.parquet", index=False)
            print(f"Computed locked final evaluation for {dataset} ({len(users)} users)")
        # They publish ONLY after all three dataset computations succeed.
        for dataset in DATASETS:
            target = root / f"data/processed/{dataset}/final_test"
            shutil.move(str(staging / dataset), str(target))
    output = {
        "selection_lock_sha256": file_sha(root / LOCK_REL),
        "release_utc": utc_now(),
        "policy": lock["evaluation_policy"],
        "dataset_results": results,
        "test_parquet_sha256": test_hashes,
    }
    write_json_exclusive(result_path, output)
    (root / "reports/final/README.md").write_text(
        final_report(lock, results), encoding="utf-8"
    )
    print("FINAL TEST RELEASE COMPLETE — results cannot be rerun with this protocol.")
    print(f"Aggregate report: {root / 'reports/final/README.md'}")


def do_render(root: Path) -> None:
    """They regenerate Markdown from published aggregates, never reopening test labels."""
    lock = json.loads((root / LOCK_REL).read_text(encoding="utf-8"))
    report = json.loads((root / "reports/final/final_results.json").read_text(encoding="utf-8"))
    if report["selection_lock_sha256"] != file_sha(root / LOCK_REL):
        raise ValueError("Aggregate result does not match the selected protocol")
    (root / "reports/final/README.md").write_text(
        final_report(lock, report["dataset_results"]), encoding="utf-8"
    )
    print("Regenerated aggregate report without accessing final-test labels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "preflight", "release", "render"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--authorize", default="")
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.command == "select":
        do_select(root)
    elif args.command == "render":
        do_render(root)
    elif args.command == "preflight":
        lock, _ = do_preflight(root)
        print("PREFLIGHT PASSED: inputs frozen, three bundles valid; NO test labels read")
        print({dataset: choice["method"] for dataset, choice in lock["choices"].items()})
    else:
        do_release(root, args.authorize)


if __name__ == "__main__":
    main()
