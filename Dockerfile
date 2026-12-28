FROM python:3.12-slim AS wheels
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE LICENSING.md COMMERCIAL_LICENSE.md PATENTS.md TRADEMARKS.md CITATION.cff CHANGELOG.md ./
COPY magicbrain/ ./magicbrain/
RUN MAGICBRAIN_NATIVE=required pip wheel --no-cache-dir --wheel-dir /wheels ".[service]"

FROM python:3.12-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    MODEL_STORAGE_PATH=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=wheels /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels "magicbrain[service]" \
    && python -c 'from magicbrain import PrototypeBank; assert PrototypeBank([[1],[-1]]).certify([1], backend="c")["prediction"] == 0' \
    && rm -rf /wheels
COPY api/ ./api/
RUN mkdir -p /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
