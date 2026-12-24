# syntax=docker/dockerfile:1

# Manifest-list digests cover both ARM64 and amd64.
FROM --platform=$BUILDPLATFORM oven/bun:1-slim@sha256:87bb0c95059d336a4f0eeb75385e4035a6027e7323ac0d91587c2fa83e44123d AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/bun.lock ./
RUN bun install --frozen-lockfile
COPY frontend/ ./
RUN bun run build

FROM python:3.14-slim-trixie@sha256:f184ac0582d6fbb935f7398493e0e2dc0a378afb0ee0ce9fe9cf42529e419f76 AS python-builder
WORKDIR /build
# Copy only the interpreter, standard library and additional runtime libraries.
# Preserve Debian's package metadata and licences in the final image for scans.
RUN set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends fonts-dejavu-core libbz2-1.0 libffi8 liblzma5; \
    mkdir -p /runtime/usr/local/bin /runtime/usr/local/lib /runtime/var/lib/dpkg/status.d; \
    cp -a /usr/local/bin/python* /runtime/usr/local/bin/; \
    cp -a /usr/local/lib/python3.14 /usr/local/lib/libpython*.so* /runtime/usr/local/lib/; \
    cd /runtime/usr/local/lib/python3.14; \
    rm -rf ensurepip site-packages idlelib tkinter turtledemo; \
    rm -f lib-dynload/_curses* lib-dynload/_dbm.* lib-dynload/_gdbm.* lib-dynload/readline.* lib-dynload/_uuid.*; \
    cd /; \
    for pkg in fonts-dejavu-core libbz2-1.0 libffi8 liblzma5; do \
      dpkg-query -s "$pkg" > "/runtime/var/lib/dpkg/status.d/$pkg"; \
      dpkg-query -L "$pkg" | grep -E '/[^/]+\.so\.[0-9.]+$|/copyright$|/DejaVuSans(-Bold)?\.ttf$' \
        | xargs -r cp -a --parents -t /runtime; \
    done; \
    mkdir -p /runtime/app/data/model_cache /runtime/app/images/thumbnails; \
    chown -R 65532:65532 /runtime/app/data /runtime/app/images

ARG INSTALL_AI=true
ARG USE_GPU=false
ARG TARGETARCH
COPY requirements-*.lock ./
RUN set -eu; set -- -r requirements-base.lock; \
    if [ "$INSTALL_AI" = true ]; then \
      if [ "$USE_GPU" = true ]; then \
        [ "$TARGETARCH" = amd64 ] || { echo "GPU wheels require amd64"; exit 1; }; \
        set -- "$@" -r requirements-gpu.lock; \
      else set -- "$@" -r requirements-cpu.lock; fi; \
    fi; \
    site=/runtime/usr/local/lib/python3.14/site-packages; \
    python -m pip --disable-pip-version-check install --target "$site" --no-cache-dir \
      --no-compile --only-binary=:all: --require-hashes "$@"; \
    rm -rf "$site/bin"

FROM --platform=$BUILDPLATFORM rust:1.100-slim@sha256:bdf548b9314415469f081d13981d641e7720fb716ca288af2006993cdf8fd819 AS compiler
ARG TARGETARCH
ARG BUILDARCH
RUN if [ "$BUILDARCH" != "$TARGETARCH" ]; then \
      case "$TARGETARCH" in \
        amd64) arch=x86-64; target=x86_64 ;; \
        arm64) arch=aarch64; target=aarch64 ;; \
        *) exit 1 ;; \
      esac && \
      apt-get update && apt-get install -y --no-install-recommends \
        "gcc-$arch-linux-gnu" "libc6-dev-$TARGETARCH-cross" && \
      rustup target add "$target-unknown-linux-gnu"; \
    fi

# Use SQLite's verified upstream amalgamation for Python's sqlite3 extension.
FROM compiler AS sqlite-builder
ADD --checksum=sha256:1d9c4569215c99f8e8e1c4a8aa405a89105de45bb1ce010a6bfba9dfa74049e8 https://www.sqlite.org/2026/sqlite-autoconf-3550000.tar.gz /tmp/sqlite.tar.gz
RUN set -eu; tar -xzf /tmp/sqlite.tar.gz --strip-components=1 sqlite-autoconf-3550000/sqlite3.c; \
    case "$TARGETARCH" in arm64) cc=aarch64-linux-gnu-gcc ;; amd64) cc=x86_64-linux-gnu-gcc ;; esac; \
    "$cc" -O2 -fPIC -shared -Wl,-soname,libsqlite3.so.0 -DSQLITE_ENABLE_COLUMN_METADATA \
      -DSQLITE_ENABLE_FTS5 -DSQLITE_ENABLE_RTREE -DSQLITE_ENABLE_MATH_FUNCTIONS \
      -o /libsqlite3.so.0 sqlite3.c -lm -ldl -pthread

FROM compiler AS gateway-builder
WORKDIR /build
COPY vendor/inky-protocol/ vendor/inky-protocol/
COPY gateway/Cargo.toml gateway/Cargo.lock gateway/
COPY gateway/src/ gateway/src/
WORKDIR /build/gateway
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    set -eu; \
    case "$TARGETARCH" in \
      arm64) target=aarch64-unknown-linux-gnu; export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc ;; \
      amd64) target=x86_64-unknown-linux-gnu; export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc ;; \
      *) exit 1 ;; \
    esac; \
    cargo build --locked --release --bin inky-gateway --target "$target"; \
    cp "target/$target/release/inky-gateway" /inky-gateway

FROM gcr.io/distroless/cc-debian13@sha256:d3060f1f46d2e4b2e11b5dfc1244df4402ec9f3e3cc2ecca5eae6bd1ee76890a
ARG USE_GPU=false
ARG INSTALL_AI=true
ENV TZ=Europe/Copenhagen USE_GPU=${USE_GPU} HOME=/tmp \
    XDG_CACHE_HOME=/app/data/model_cache PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    LD_LIBRARY_PATH=/usr/local/lib
COPY --from=python-builder /runtime/ /
COPY --from=sqlite-builder /libsqlite3.so.0 /usr/local/lib/
COPY --from=gateway-builder /inky-gateway /usr/local/bin/inky-gateway
WORKDIR /app
COPY --from=frontend-builder /frontend/dist /app/frontend/dist
COPY backend /app/backend
COPY --from=frontend-builder /frontend/node_modules/@duckduckgo/autoconsent/dist/autoconsent.standalone.js /app/backend/services/providers/assets/autoconsent.standalone.js
COPY wsgi.py gunicorn_config.py entrypoint.py /app/
USER 65532:65532
RUN ["python", "-c", "import os,sqlite3,ssl,gunicorn,paramiko,pillow_heif; from PIL import features,ImageFont; from backend.services.pi_setup import verify_release; from backend.services.providers.webpage import has_autoconsent_bundle; verify_release(); assert has_autoconsent_bundle(); assert sqlite3.sqlite_version=='3.55.0' and features.check('libjpeg_turbo'); ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14); os.environ['INSTALL_AI']!='true' or __import__('onnxruntime')"]
EXPOSE 5001
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import http.client; c=http.client.HTTPConnection('127.0.0.1',5001,timeout=5); c.request('GET','/health'); raise SystemExit(c.getresponse().status!=200)"]
ENTRYPOINT ["python", "/app/entrypoint.py"]
