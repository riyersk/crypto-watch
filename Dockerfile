# syntax=docker/dockerfile:1

# uv version used to install dependencies; matches the version that wrote uv.lock.
ARG UV_VERSION=0.12
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---- Build stage: install locked dependencies into a virtualenv with uv ----
FROM python:3.12-slim AS builder

COPY --from=uv /uv /bin/uv

# Compile bytecode for faster startup; use the image's Python, never download one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app
# Dependencies only (not the code), so this layer is cached until the lockfile changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-default-groups

# ---- Runtime stage: just Python, the virtualenv and the serving code ----
FROM python:3.12-slim

# Links the image in GHCR to this repository, so the repository's workflows
# (and their short-lived tokens) can pull it.
LABEL org.opencontainers.image.source="https://github.com/siyer5_ncstate/crypto-watch"

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY app/ app/
COPY feature_store/ feature_store/
COPY features/ features/
COPY model/ model/

# Which code this is, for /health and /metrics (app_info). The pipelines pass
# the release (or sha-<commit> for a branch build) and the commit.
ARG APP_VERSION=""
ARG APP_COMMIT=""
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/models/model.pt \
    APP_VERSION=$APP_VERSION \
    APP_COMMIT=$APP_COMMIT

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
