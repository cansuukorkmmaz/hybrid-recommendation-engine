# syntax=docker/dockerfile:1

# ---------- build stage: build a wheel ----------
FROM python:3.12-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m build --wheel --outdir /dist

# ---------- runtime stage ----------
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HYBRIDREC_MODEL_PATH=/app/artifacts/model.joblib
WORKDIR /app

COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl \
    && useradd --create-home --uid 10001 appuser
COPY configs ./configs

# Bake a demo model so the image works out of the box.
# Mount your own artifact over /app/artifacts to serve real data.
RUN hybridrec generate-data --out /app/data/synthetic --log-level WARNING \
    && hybridrec train --data /app/data/synthetic --out /app/artifacts/model.joblib --log-level WARNING \
    && chown -R appuser:appuser /app

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "hybridrec.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
