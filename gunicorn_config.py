"""Gunicorn configuration.

Uses a single multi-threaded worker so SQLite, APScheduler, and the background
AI tagging queue run cleanly in-process without cross-process lock contention.
"""

bind = "0.0.0.0:5001"
workers = 1
worker_class = "gthread"
threads = 8
timeout = 180
accesslog = "-"
errorlog = "-"
loglevel = "info"
