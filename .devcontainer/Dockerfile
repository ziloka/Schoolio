# FROM mcr.microsoft.com/devcontainers/python:3-3.10-trixie
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# sudo find /usr/ -name 'libcuda.so.*
# ENV LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda-12.6/compat/

RUN echo "/usr/local/cuda-12.6/compat/" >> /etc/ld.so.conf \
    && ldconfig \
    && apt-get update \
    && apt-get install -y curl ccache libgl-dev libglib2.0-0t64 poppler-utils

COPY pyproject.toml uv.lock .python-version ./

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && . $HOME/.local/bin/env \
    && uv venv \
    && uv sync