from __future__ import annotations

import logging

from receipts.application.services import ProcessReceipt
from receipts.config import get_settings
from receipts.infrastructure.db.repositories import SqlJobRepository, SqlReceiptRepository
from receipts.infrastructure.db.session import session_scope
from receipts.infrastructure.ocr.factory import OcrEngineResolver
from receipts.infrastructure.queue.celery_app import celery_app
from receipts.infrastructure.storage.factory import build_storage

logger = logging.getLogger(__name__)


@celery_app.task(name="receipts.process_receipt")
def process_receipt_task(receipt_id: str, job_id: str) -> None:
    settings = get_settings()
    session = session_scope()
    try:
        receipts = SqlReceiptRepository(session)
        jobs = SqlJobRepository(session)
        storage = build_storage(settings)
        resolver = OcrEngineResolver(settings)
        ProcessReceipt(settings, receipts, jobs, storage, resolver).execute(receipt_id, job_id)
    except Exception:
        logger.exception("OCR task failed for receipt %s", receipt_id)
        raise
    finally:
        session.close()
