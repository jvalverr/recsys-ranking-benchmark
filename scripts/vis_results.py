import json
from pathlib import Path

path = Path("reports/final/final_results.json")
report = json.loads(path.read_text(encoding="utf-8"))

for dataset, result in report["dataset_results"].items():
    ndcg = result["metrics"]["ndcg"]
    validation = result["validation_ndcg_at_10"]
    test = ndcg["mean"]
    delta = result["validation_test_delta_ndcg"]

    print(f"\n{dataset}")
    print(f"Validation NDCG@10: {validation:.6f}")
    print(f"Final test NDCG@10: {test:.6f}")
    print(f"Generalization gap: {delta:+.6f}")
    print(
        f"Test 95% CI: "
        f"[{ndcg['ci_low']:.6f}, {ndcg['ci_high']:.6f}]"
    )
    print(
        f"Candidate Recall: "
        f"{result['candidate_recall_micro']:.2%}"
    )
    print(
        f"Fallback rate: "
        f"{result['fallback_rate']:.2%}"
    )
