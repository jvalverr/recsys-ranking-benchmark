"""Create validated model-serving bundles from finished Stages 03–05 artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from recsys.serving import DATASETS, build_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    path = build_bundle(args.project_root, args.dataset, overwrite=args.overwrite)
    spec = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "bundle": str(path), "dataset": args.dataset,
        "cutoff_utc": spec["cutoff_utc"],
        "snapshot_statistics": spec["snapshot_statistics"],
        "artifacts_verified": len(spec["files_sha256"]),
    }, indent=2))


if __name__ == "__main__":
    main()
