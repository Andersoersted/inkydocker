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

# ===== STAGE 3: FINAL RUNTIME IMAGE =====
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
COPY wsgi.py gunicorn_config.py entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh

EXPOSE 5001

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:5001/health || exit 1

CMD ["/app/entrypoint.sh"]
