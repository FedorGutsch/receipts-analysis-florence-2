from __future__ import annotations

import logging

from celery import Celery

from receipts.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()

celery_app = Celery(
    "receipts",
    broker=settings.celery_broker_url,
    include=["receipts.infrastructure.queue.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_backend=None,
    task_default_queue="ocr",
    task_routes={"receipts.process_receipt": {"queue": "ocr"}},
    task_always_eager=settings.celery_task_always_eager,
    task_eager_propagates=True,
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_time_limit=settings.ocr_timeout_s,
    task_soft_time_limit=max(30, settings.ocr_timeout_s - 60),
    broker_connection_retry_on_startup=True,
    timezone="UTC",
    enable_utc=True,
)
