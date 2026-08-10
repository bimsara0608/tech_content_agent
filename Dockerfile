# =============================================================================
# Tech Content Agent V1 — Dockerfile
# =============================================================================
# Python 3.12 + FFmpeg for video rendering
# =============================================================================

FROM python:3.12-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsm6 \
    libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy dependency specification first (for Docker layer caching)
COPY pyproject.toml ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p data/assets data/renders data/db brand/logo brand/fonts brand/templates

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "from src.config import get_settings; print('OK')" || exit 1

# Default command: run the Telegram bot
CMD ["python", "-m", "src.cli", "run"]
