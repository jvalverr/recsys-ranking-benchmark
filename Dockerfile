# They use a supported slim Python image and do not bake private user histories into layers.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    RECSYS_CONFIG=/app/configs/serving.toml \
    RECSYS_BUNDLE_ROOT=/models
WORKDIR /app

COPY requirements-serving*.txt /app/
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && if [ -f requirements-serving-lock.txt ]; then \
         pip install --no-cache-dir -r requirements-serving-lock.txt; \
       else \
         pip install --no-cache-dir -r requirements-serving.txt; \
       fi

COPY pyproject.toml README.md requirements.txt /app/
COPY src /app/src
COPY api /app/api
COPY configs/serving.toml /app/configs/serving.toml
RUN pip install --no-cache-dir -e . --no-deps \
    && useradd --uid 10001 --create-home appuser \
    && mkdir -p /models \
    && chown appuser:appuser /models

USER appuser
EXPOSE 8000
# They mount prebuilt bundles read-only at /models.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
