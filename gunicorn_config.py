"""Gunicorn settings for the web interface."""
bind = "0.0.0.0:5001"
workers = 2
worker_class = "gthread"
threads = 8
# Taking a website screenshot can take a minute or more.
timeout = 180
graceful_timeout = 30
accesslog = None  # set to "-" to log every request
errorlog = "-"
loglevel = "warning"
