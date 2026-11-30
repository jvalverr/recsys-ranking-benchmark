"""Exercise the deployed API and a genuine fallback recommendation locally."""
from __future__ import annotations

import argparse
import json
import os

from fastapi.testclient import TestClient

from api.main import app
from recsys.serving import DATASETS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--user-id", default="__cold_start_test_user__")
    parser.add_argument("--model", choices=(
        "rrf", "logistic", "lightgbm_classifier", "lambdamart"
    ), default="rrf")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        token = os.getenv("RECSYS_API_KEY")
        headers = {"X-API-Key": token} if token else {}
        response = client.post("/recommend", headers=headers, json={
            "dataset": args.dataset, "user_id": args.user_id,
            "model": args.model, "top_k": args.top_k,
        })
        response.raise_for_status()
        answer = response.json()
        assert answer["recommendations"], "No recommendations were returned"
        assert len({r["item_id"] for r in answer["recommendations"]}) == len(
            answer["recommendations"]
        )
        print(json.dumps({
            "health": health.json(),
            "inference": answer,
            "monitoring": client.get("/metrics", headers=headers).json(),
        }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
