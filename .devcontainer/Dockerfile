# https://docs.astral.sh/uv/guides/integration/docker/#caching
#
# No system CUDA needed — PyTorch bundles its own CUDA runtime.
# Only system deps are for opencv (libgl/libglib) and pdfplumber (poppler).
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       curl libgl-dev libglib2.0-0t64 poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock .python-version ./

ENV UV_LINK_MODE=copy \
    UV_CACHE_DIR=/root/.cache/uv

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN uv sync --locked --no-install-project