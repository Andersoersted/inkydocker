#!/bin/sh
# Prepare the database, then start Redis, the web app, the worker and the scheduler.
set -e
mkdir -p /app/data /app/images
cd /app
# Create or upgrade the database once, before the processes start in parallel.
python -c "import app" && echo "Database ready."
exec /usr/bin/supervisord -c /app/supervisord.conf
