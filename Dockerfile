# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.12

# --- Build stage: install runtime dependencies into an isolated virtualenv ---------------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
COPY pyproject.toml ./
# Install only the declared dependencies, so this layer is cached until they change.
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" > requirements.txt \
    && pip install -r requirements.txt


# --- Runtime stage ------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

# Optional OCR for scanned documents: --build-arg INSTALL_TESSERACT=true
# TESSERACT_LANGS takes Debian language codes, e.g. "eng deu fra".
ARG INSTALL_TESSERACT=false
ARG TESSERACT_LANGS="eng"
RUN if [ "$INSTALL_TESSERACT" = "true" ]; then \
        packages="tesseract-ocr"; \
        for lang in $TESSERACT_LANGS; do packages="$packages tesseract-ocr-$lang"; done; \
        apt-get update \
        && apt-get install -y --no-install-recommends $packages \
        && rm -rf /var/lib/apt/lists/*; \
    fi

RUN groupadd --system app \
    && useradd --system --gid app --no-create-home --home-dir /nonexistent \
       --shell /usr/sbin/nologin app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=builder /opt/venv /opt/venv
WORKDIR /srv
# Code stays root-owned and read-only for the runtime user.
COPY app ./app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:8000' + os.environ.get('API_PREFIX', '/api/v1') + '/health', timeout=3)"]

# A single worker: results live in an in-memory store that is not shared between processes.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-server-header"]
