# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.14
ARG NODE_VERSION=26
ARG USE_GPU=false
ARG INSTALL_AI=true

# ===== STAGE 1: FRONTEND BUILD =====
FROM node:${NODE_VERSION}-slim AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY frontend/ ./
RUN npm run build

# ===== STAGE 2: PYTHON DEPENDENCIES =====
FROM python:${PYTHON_VERSION}-slim AS python-builder

ARG USE_GPU
ARG INSTALL_AI

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    libffi-dev \
    libssl-dev \
    libjpeg-dev \
    zlib1g-dev \
    libpng-dev \
    libfreetype6-dev \
    libheif-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt requirements-ml.txt ./

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

RUN if [ "$INSTALL_AI" = "true" ]; then \
      if [ "$USE_GPU" = "true" ]; then \
        sed -i 's/^onnxruntime/onnxruntime-gpu[cuda,cudnn]/' requirements-ml.txt; \
      fi && pip install -r requirements-ml.txt; \
    fi

# ===== STAGE 3: VERIFIED PI SETUP FILES =====
FROM python:${PYTHON_VERSION}-slim AS pi-builder

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates mtools xz-utils
WORKDIR /build
ADD --checksum=sha256:90ecad90745ae6eaaed5d3ae1641496ad076d77a9117a752ed98afbbd6ad92d4 https://downloads.raspberrypi.com/raspios_lite_arm64/images/raspios_lite_arm64-2026-12-11/2026-12-11-raspios-trixie-arm64-lite.img.xz base.img.xz
COPY backend/services/pi_setup.py backend/services/pi_setup.py
COPY build_pi_setup.py ./
RUN python build_pi_setup.py
COPY build_pi_image.py ./
RUN python build_pi_image.py

# ===== STAGE 4: FINAL RUNTIME IMAGE =====
FROM python:${PYTHON_VERSION}-slim

ARG USE_GPU
ARG PYTHON_VERSION

ENV TZ=Europe/Copenhagen \
    USE_GPU=${USE_GPU} \
    XDG_CACHE_HOME=/app/data/model_cache \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tzdata \
    fonts-dejavu-core \
    libgomp1 \
    libjpeg62-turbo \
    libpng16-16t64 \
    libfreetype6 \
    libheif1 \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

RUN mkdir -p /app/data /app/data/model_cache /app/images /app/images/thumbnails

WORKDIR /app

COPY --from=python-builder /usr/local/lib/python${PYTHON_VERSION}/site-packages /usr/local/lib/python${PYTHON_VERSION}/site-packages
COPY --from=python-builder /usr/local/bin /usr/local/bin
COPY --from=frontend-builder /frontend/dist /app/frontend/dist

COPY backend /app/backend
COPY --from=pi-builder /build/backend/pi /app/backend/pi
COPY wsgi.py gunicorn_config.py entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh

# Check the actual served file in the final image, including resumable downloads.
RUN python - <<'PY'
import tempfile
from backend.app import create_app
from backend.services import pi_setup

with tempfile.TemporaryDirectory() as work:
    app = create_app(config_overrides={
        "START_SCHEDULER": False, "START_TAGGER_WORKER": False, "AUTO_TAG_ON_UPLOAD": False,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{work}/test.sqlite",
    })
    client = app.test_client()
    info = client.get("/api/v1/devices/setup-info").get_json()
    image = info["pi_image"]
    with client.get("/api/v1/devices/setup-image/" + image["name"], headers={"Range": "bytes=0-5"}) as res:
        assert res.status_code == 206 and res.data == b"\xfd7zXZ\x00"
        assert res.content_range.length == image["size"] and res.get_etag()[0] == image["sha256"]
    script = client.post("/api/v1/devices/setup-bundle", json={"format": "cloud-init"})
    assert script.status_code == 200 and pi_setup.installer_payload().encode() in script.data
    print("Verified Pi downloads", image["name"], image["sha256"])
PY

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:5001/health || exit 1

CMD ["/app/entrypoint.sh"]
