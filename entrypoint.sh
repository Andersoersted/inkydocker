#!/bin/bash
# One public listener. Gunicorn and the event channel live on private sockets.
set -euo pipefail
umask 077
mkdir -p /app/data /app/data/model_cache /app/images /app/images/thumbnails
export INKY_INTERNAL_TOKEN
INKY_INTERNAL_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(32))')
export INKY_BACKEND_SOCKET=/tmp/inky-backend.sock
export INKY_EVENTS_SOCKET=/tmp/inky-events.sock
gunicorn -c /app/gunicorn_config.py wsgi:app &
backend=$!
inky-gateway &
gateway=$!
shutdown() {
    trap - EXIT INT TERM
    kill -TERM "$gateway" "$backend" 2>/dev/null || true
    wait "$gateway" "$backend" 2>/dev/null || true
}
trap shutdown EXIT
trap 'exit 0' INT TERM
wait -n "$gateway" "$backend" || true
echo "One of the hub processes exited unexpectedly" >&2
exit 1
