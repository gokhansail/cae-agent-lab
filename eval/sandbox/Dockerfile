# Sandbox of the code tasks: model-written code is tested in this image.
# Build, from the repository root:
#   docker build -t caeagent-sandbox:latest eval/sandbox
# The base is pinned by its multi-arch index digest.
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

# OpenGL and X libraries the VTK wheel loads, and EGL / OSMesa for rendering
# without a display. The apt versions are not pinned.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libosmesa6 libx11-6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# VTK and its dependencies, versions and hashes from uv.lock.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary :all: --require-hashes \
        -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt
