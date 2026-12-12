#!/bin/sh
set -e

mkdir -p /app/data /app/data/model_cache /app/images /app/images/thumbnails

echo "Starting InkyDocker..."
exec gunicorn -c /app/gunicorn_config.py wsgi:app
