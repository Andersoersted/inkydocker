# syntax=docker/dockerfile:1
FROM python:3.12-slim

# USE_GPU=true installs the CUDA build of PyTorch (much larger image).
ARG USE_GPU=false
# Tagging models to bake into the image: "small", "small medium", "small medium large" or "" for none.
# Others are downloaded the first time they are used.
ARG PRELOAD_MODELS="small"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    TZ=Europe/Copenhagen

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl redis-server supervisor tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch first (largest, rarely changes) so it stays cached between builds.
RUN if [ "$USE_GPU" = "true" ]; then pip install torch torchvision; \
    else pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu; fi

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY services/tagging.py services/imaging.py /tmp/preload/services/
RUN cd /tmp/preload && touch services/__init__.py && for size in $PRELOAD_MODELS; do \
      python -c "import sys; from services.tagging import _load; _load(sys.argv[1])" "$size" || exit 1; \
    done && rm -rf /tmp/preload

COPY . .
RUN chmod +x /app/entrypoint.sh

EXPOSE 5001
VOLUME ["/app/data", "/app/images"]
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -fsS http://localhost:5001/healthz || exit 1

CMD ["/app/entrypoint.sh"]
