from __future__ import annotations

from collections.abc import Generator

from fastapi import Depends
from sqlalchemy.orm import Session

from receipts.config import Settings, get_settings
from receipts.domain.ports import ObjectStorage
from receipts.infrastructure.db.repositories import (
    SqlBenchmarkRepository,
    SqlJobRepository,
    SqlReceiptRepository,
)
from receipts.infrastructure.db.session import get_session_factory
from receipts.infrastructure.ocr.factory import build_ocr_engine
from receipts.infrastructure.queue.publisher import CeleryTaskQueue
from receipts.infrastructure.storage.factory import build_storage


def get_db() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def get_receipts(session: Session = Depends(get_db)) -> SqlReceiptRepository:
    return SqlReceiptRepository(session)


def get_jobs(session: Session = Depends(get_db)) -> SqlJobRepository:
    return SqlJobRepository(session)


def get_benchmarks(session: Session = Depends(get_db)) -> SqlBenchmarkRepository:
    return SqlBenchmarkRepository(session)


def get_storage(settings: Settings = Depends(get_settings)) -> ObjectStorage:
    return build_storage(settings)


def get_queue() -> CeleryTaskQueue:
    return CeleryTaskQueue()


def get_engine(settings: Settings = Depends(get_settings)):
    return build_ocr_engine(settings)
