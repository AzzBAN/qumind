# syntax=docker/dockerfile:1.7
# One image, two entrypoints: `qumind-api` (default CMD) and `qumind-worker`
# (compose `command:`). The migrate job reuses it with `alembic upgrade head`.
# Base images are pinned by digest; bump deliberately (Dependabot docker ecosystem).

ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.9@sha256:538e0b39736e7feae937a65983e49d2ab75e1559d35041f9878b7b7e51de91e4

FROM ${UV_IMAGE} AS uv

# ---- builder: resolve and install locked, production-only dependencies ----
FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /uvx /usr/local/bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app

# Dependencies first (cached unless the lockfile changes).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Then the project itself.
COPY README* ./
COPY qumind ./qumind
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# ---- runtime: no uv, no build tools, non-root ----
FROM ${PYTHON_IMAGE} AS runtime
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    QUMIND_API_HOST=0.0.0.0 \
    QUMIND_FILE_STORAGE_ROOT=/var/lib/qumind/files

RUN groupadd --system --gid 10001 qumind \
    && useradd --system --uid 10001 --gid qumind --no-create-home --shell /usr/sbin/nologin qumind \
    && install -d -o qumind -g qumind /var/lib/qumind/files

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
# Alembic needs its config and scripts at runtime (migrate job).
COPY alembic.ini ./
COPY migrations ./migrations

USER 10001:10001
VOLUME ["/var/lib/qumind/files"]
EXPOSE 8000
# Configuration comes only from QUMIND_* environment variables at run time; none are baked in.
CMD ["qumind-api"]
