# CPE180P Production Container for EdgePPE-Vision FastAPI + ONNX Runtime
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EDGEPPE_HOST=0.0.0.0 \
    EDGEPPE_PORT=8000 \
    EDGEPPE_MODEL=int8

WORKDIR /app

# Install minimal system libraries required by headless OpenCV & healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY backend_server/requirements.txt /app/backend_server/requirements.txt
RUN pip install --no-cache-dir -r /app/backend_server/requirements.txt

# Copy application code and model metadata/weights (mount or bake models/ at build/run)
COPY backend_server /app/backend_server
COPY models /app/models

# Create non-root user and writable logs/uploads directories
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser \
    && mkdir -p /app/logs /app/backend_server/static/uploads \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

WORKDIR /app/backend_server
CMD ["python", "run_server.py", "--host", "0.0.0.0", "--port", "8000", "--model", "int8"]
