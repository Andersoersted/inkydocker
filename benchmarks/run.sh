#!/bin/sh
# Use temporary Linux containers for HEVC support, including on macOS.
set -eu
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export COPYFILE_DISABLE=1

# Pass only benchmark sources and the standalone app renderer into the containers.
# Pipes also work with a Docker VM that has no shared workspace mount.
tar -cf - benchmarks/Cargo.toml benchmarks/Cargo.lock benchmarks/render.rs |
    docker run --rm -i -w /tmp/bench rust:1.100-slim@sha256:391b75c3f92c9be38199a8c5b93a4e05394f1b33e288aac99f327706f918a578 sh -ec '
        tar xf -
        cargo build --locked --release --manifest-path benchmarks/Cargo.toml >&2
        cat benchmarks/target/release/inky-render-bench
    ' > "$work/inky-render-bench"
chmod +x "$work/inky-render-bench"

tar -cf - benchmarks/render.py backend/__init__.py backend/services/__init__.py \
    backend/services/image_processing.py -C "$work" inky-render-bench |
    docker run --rm -i -w /tmp/bench -e VIPS_CONCURRENCY="${VIPS_CONCURRENCY:-1}" \
        python:3.14-slim-trixie@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e sh -ec '
        tar xf -
        apt-get update -qq >&2
        apt-get install -y --no-install-recommends libvips42t64 libheif-plugin-libde265 >&2
        python -m pip install Pillow==13.0.0 pillow-heif==1.9.0 pyvips==3.2.0 >&2
        exec python -B benchmarks/render.py --rust ./inky-render-bench "$@"
    ' bench "$@"
