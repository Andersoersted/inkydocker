#!/usr/bin/env bash
# Resolve the Python 3.14 Linux environments used by Docker. Requires uv.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sed 's/^onnxruntime/onnxruntime-gpu[cuda,cudnn]/' requirements-ml.txt > "$work/gpu.in"
for arch in x86_64 aarch64; do
    compile=(uv pip compile --upgrade --no-header --generate-hashes --no-annotate --only-binary=:all:
             --python-version 3.14 --python-platform "$arch-unknown-linux-gnu")
    "${compile[@]}" requirements.txt -o "$work/base-$arch.lock" >/dev/null
    # Keep common dependencies in the base lock, including any shared by AI.
    omit=()
    while read -r name; do omit+=(--no-emit-package "$name"); done < <(sed -n 's/^\([a-z0-9._-]*\)==.*/\1/p' "$work/base-$arch.lock")
    for mode in cpu gpu; do
        input=requirements-ml.txt
        if [ "$mode" = gpu ]; then
            [ "$arch" = x86_64 ] || continue
            input="$work/gpu.in"
        fi
        "${compile[@]}" "$input" -c "$work/base-$arch.lock" "${omit[@]}" -o "$work/$mode-$arch.lock" >/dev/null
    done
done
# Both CPU targets must resolve to one set of pins and approved wheel hashes.
for mode in base cpu; do
    diff -u "$work/$mode-x86_64.lock" "$work/$mode-aarch64.lock"
done
for mode in base cpu gpu; do
    cp "$work/$mode-x86_64.lock" "requirements-$mode.lock"
done
