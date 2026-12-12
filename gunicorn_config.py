"""Gunicorn configuration.

Uses a single multi-threaded worker so SQLite, the deadline scheduler and the background
AI tagging queue run cleanly in-process without cross-process lock contention.
"""

import os

bind = "unix:" + os.environ.get("INKY_BACKEND_SOCKET", "/tmp/inky-backend.sock")
umask = 0o077
workers = 1
worker_class = "gthread"
threads = 8
timeout = 180
accesslog = "-"
errorlog = "-"
loglevel = "info"
