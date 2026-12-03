"""
Celery application (background image tagging).

Kept free of heavy imports so the web server can queue tasks cheaply.
"""
from celery import Celery

from config import Config

celery = Celery("inkydocker", broker=Config.REDIS_URL, backend=Config.REDIS_URL, include=["tasks"])
celery.conf.update(
    task_ignore_result=True,
    result_expires=3600,
    broker_connection_retry_on_startup=True,
    worker_hijack_root_logger=False,
    worker_prefetch_multiplier=1,
    task_time_limit=900,
    task_soft_time_limit=840,
)

def flask_app():
    from app import app  # imported lazily: app.py imports the routes, which import tasks

    return app


class FlaskTask(celery.Task):
    """Run every task inside a Flask application context (for the database)."""

    def __call__(self, *args, **kwargs):
        with flask_app().app_context():
            return super().__call__(*args, **kwargs)


celery.Task = FlaskTask
