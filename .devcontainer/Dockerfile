# https://docs.astral.sh/uv/guides/integration/docker/#caching

# dependent on inference engine
# currently using vLLM, requires cuda 12.8 for prebuilt
FROM nvidia/cuda:12.9.0-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN echo "/usr/local/cuda-12.6/compat/" >> /etc/ld.so.conf \
    && ldconfig \
    && apt-get update \
    && apt-get install -y curl ccache libgl-dev libglib2.0-0t64 poppler-utils

COPY pyproject.toml uv.lock .python-version ./

ENV UV_LINK_MODE=copy \
    UV_CACHE_DIR=/root/.cache/uv

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN uv sync --locked --no-install-project
# RUN uv sync