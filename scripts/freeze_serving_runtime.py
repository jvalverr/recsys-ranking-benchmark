"""Pin the API runtime packages to the environment that serialized its estimators."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

PACKAGES = (
    "fastapi", "uvicorn", "pydantic", "numpy", "pandas", "scipy",
    "scikit-learn", "lightgbm", "joblib",
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    target = root / "requirements-serving-lock.txt"
    lines = [
        "# They pin the dependencies used by the fitted Stage 05 models.",
        "# Regenerate after updating the trained model artifacts.",
        *(f"{name}=={version(name)}" for name in PACKAGES),
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Pinned serving runtime: {target}")


if __name__ == "__main__":
    main()
