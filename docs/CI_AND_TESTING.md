# Continuous Integration and Verification

The repository uses **GitHub Actions** to check code behavior with **synthetic fixtures** and to build a Docker image without distributing the original datasets, user-history snapshots or fitted model bundles.

[Project overview](../README.md) · [Workflow definition](../.github/workflows/ci.yml) · [Deployment](DEPLOYMENT.md) · [Serving evidence](../reports/serving/README.md)

## Verification boundaries

There are two complementary validation environments:

| Environment | What it proves | What it does **not** prove |
|:--|:--|:--|
| **GitHub-hosted CI** | Clean-environment importability, fixture-based unit/integration tests, public visual regeneration, lint of selected scripts, Docker image **build** | Real inference with private model bundles, production deployment or live traffic |
| **Local Docker deployment** | Actual API startup with the three prebuilt bundles, HTTP requests, supervised scoring, historical-user retrieval, numerical parity and robustness | External cloud operation, horizontal scaling, production SLAs or online feedback improvement |

After the documented NumPy/PyArrow dependency correction, the user confirmed that the GitHub Actions workflow passed. Workflow status and timing remain specific to the latest GitHub run; consult the [Actions page](https://github.com/jvalverr/recsys-ranking-benchmark/actions) for the current result.

## GitHub Actions jobs

The source of truth is [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), triggered on pushes to `main`, pull requests and manual dispatch. It requests read-only repository permissions.

### Python tests (synthetic fixtures)

The job runs on `ubuntu-latest` with Python **3.12** and performs:

1. Source checkout and Python/pip cache initialization.
2. Installation of the Linux OpenMP runtime (`libgomp1`) for relevant model dependencies.
3. Dependency installation from `requirements.txt` and `requirements-serving-lock.txt`, followed by editable project installation and `pip check`.
4. Explicit **NumPy 1.26.4 / PyArrow 25.0.1** compatibility verification.
5. Pillow import check (the portfolio visual dependency is already consolidated into `requirements.txt`).
6. Full `pytest` suite using repository fixtures, without real original datasets.
7. Reconstruction of a public results plot from the **already released aggregate** `final_results.json`.
8. Rendering of the recorded demo GIF from the checked-in sanitized response; **no live API is contacted**.
9. Ruff checks for the new demonstration and chart modules.

The workflow explicitly constrains `httpx` for the FastAPI/Starlette testing stack. Any additions or changes to dependencies should preserve compatibility with the models' pinned scientific libraries and be validated in both CI and local inference tests.

### Docker image build (no private serving bundles)

The second job checks that versioned Docker inputs exist and runs:

```bash
docker build --tag recsys-ranking-benchmark:ci .
```

This job verifies **image construction**, not live readiness. It deliberately does not download datasets, include snapshots in the build context, run all three models or deploy the image to a registry. The private bundles remain mounted locally when a real service is launched with Compose.

## Recorded test evidence

Before the portfolio checks were introduced, the complete locally executed repository suite reported **74 tests passed** (with 10 nonfatal third-party deprecation warnings). Later, the user confirmed that the full CI workflow completed successfully following dependency corrections. **Do not interpret the older number 74 as the total number of tests in every subsequent run.**

Test coverage includes ingestion, exploratory analysis, chronological splitting, sparse retrieval, ranker training and feature parity, aggregate evaluation, evaluation-release guards, HTTP request behavior, snapshot integrity, cold-start fallback and performance workload utilities. The portfolio checks additionally validate demo rendering and plot generation from public fixtures.

Run the complete suite locally:

```bash
python -m pytest tests/ -q
```

For the critical engineering paths:

```bash
python -m pytest \
  tests/test_serving.py \
  tests/test_serving_integration.py \
  tests/test_portfolio_demo.py -v
```

The real-bundle checks **require local artifacts** and Docker; run them after `docker compose up -d`:

```bash
python -m scripts.verify_docker
python -m scripts.verify_docker_parity
python -m scripts.verify_serving_robustness
```

Their success is complementary to fixture tests: a passing CI image build alone does not validate the real API model registry.

## Reproducing the CI environment

The workflow uses pinned versions of the model libraries from `requirements-serving-lock.txt` and constrains **PyArrow 25.0.1**, compatible with NumPy 1.26.4 in this setup. A previously observed CI failure was:

```text
ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4
```

The issue occurred **during test collection**, before the scientific tests ran: an unconstrained PyArrow release was incompatible with the pinned NumPy version. It was resolved by constraining PyArrow in the workflow, not by upgrading NumPy and invalidating model reproducibility.

To reproduce the relevant dependency set in a **new Python 3.12 environment**:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-serving-lock.txt \
  'pyarrow==25.0.1' 'httpx>=0.27,<2'
python -m pip install -e . --no-deps
python -m pip check
python -m pytest tests/ -q
```

If using the established macOS Python 3.13.2 environment in which the models were originally fitted, **do not replace its trained-library versions without a controlled compatibility check**. The CI pins are intended for the clean Linux Python 3.12 runner, not as an instruction to overwrite the existing developer environment.

## Maintaining CI quality

- Keep sensitive `data/`, serving snapshots, fitted estimators, API keys and `demo/output/` excluded from the repository.
- Preserve the **single authorized held-out evaluation** and its receipt; fixture tests and plot regeneration must not read held-out labels or call the `release` command.
- When adding new algorithms, add deterministic synthetic fixtures and parity checks; do not depend on private dataset downloads in CI.
- Do not conflate *passing unit tests* with *model validity* or *measured service capacity*.
- Consult the actual error log under the failing job. An **exit code 2 during collection** signals a test import/collection failure, not necessarily a model or algorithm defect.

[Back to the project overview](../README.md)
