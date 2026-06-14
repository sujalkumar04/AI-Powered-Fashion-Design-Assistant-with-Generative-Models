"""
Celery application for asynchronous generation tasks.

Start a worker with:

    celery -A api.worker.celery_app:celery_app worker --loglevel=info --concurrency=1

(Use --concurrency=1 for a single GPU so generations don't contend for VRAM.)
"""

from __future__ import annotations

from celery import Celery

from api.core.config import settings

celery_app = Celery(
    "fashion",
    broker=settings.broker_url,
    backend=settings.result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    result_expires=settings.result_ttl_seconds,
    worker_prefetch_multiplier=1,   # fair dispatch for long GPU tasks
    task_acks_late=True,
    imports=["api.worker.tasks"],   # register task functions
)
