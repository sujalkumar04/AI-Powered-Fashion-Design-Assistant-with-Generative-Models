# ============================================================
# AI-Powered Fashion Design Assistant — single image for API,
# Celery worker, and Gradio (same code, different commands).
#
# GPU vs CPU is selected at BUILD time via TORCH_VARIANT:
#   CPU   : --build-arg TORCH_VARIANT=cpu     (default)
#   CUDA  : --build-arg TORCH_VARIANT=cu121   (or cu118)
# CUDA torch wheels bundle their own runtime libs, so a slim base
# works; the host GPU is exposed at RUN time by the nvidia runtime
# (see docker-compose.gpu.yml).
# ============================================================
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE} AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    PYTHONPATH=/app

WORKDIR /app

# System libs: OpenCV (libgl1, libglib2.0-0), OpenMP (libgomp1),
# git for any VCS installs, curl for healthchecks.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# --- PyTorch first (its own cache layer; matches the chosen variant) ---
ARG TORCH_VARIANT=cpu
RUN pip install --upgrade pip && \
    pip install torch torchvision \
        --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}"

# --- Remaining dependencies (torch already satisfied above) ---
COPY requirements.txt .
RUN pip install -r requirements.txt

# --- Application code ---
COPY . .

# Persisted at runtime via volumes; created so non-mounted runs still work.
RUN mkdir -p data/processed/outputs data/processed/uploads data/processed/chroma /models/hf

EXPOSE 8000 7860

# Default command runs the API; compose overrides it for worker / gradio.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
