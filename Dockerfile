# Production Google Cloud Run Studio Container for BarLock v0.4.0 (Apache-2.0)
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    BARLOCK_CACHE_DIR=/opt/barlock_cache \
    BARLOCK_PROJECTS_ROOT=/tmp/barlock_projects \
    PORT=8080

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 libgl1 libglib2.0-0 fonts-dejavu-core ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY barlock ./barlock

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[cpu-audit]" "google-genai>=1.5.0" "google-cloud-storage>=2.18.0" && \
    python -c "from barlock.identity.vault import ensure_yunet_onnx, ensure_auraface_onnx; ensure_yunet_onnx(); ensure_auraface_onnx(allow_download=True)"

EXPOSE 8080
CMD ["python", "-m", "uvicorn", "barlock.server.saas_api:app", "--host", "0.0.0.0", "--port", "8080"]
