from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from receipts.domain.job import JobStatus, ProcessingJob
from receipts.domain.money import Money
from receipts.domain.ports import BenchmarkSummary
from receipts.domain.receipt import Receipt, ReceiptData, ReceiptItem, ReceiptStatus

from .models import (
    BenchmarkRowORM,
    BenchmarkRunORM,
    ProcessingJobORM,
    ReceiptItemORM,
    ReceiptORM,
    ReceiptRevisionORM,
)


def _money(value: Money | None):
    return value.amount if value is not None else None


def _to_receipt(row: ReceiptORM) -> Receipt:
    items = tuple(
        ReceiptItem(
            name=item.name,
            qty=item.qty,
            unit_price=Money(item.unit_price) if item.unit_price is not None else None,
            amount=Money(item.amount) if item.amount is not None else None,
        )
        for item in row.items
    )
    document = row.document or row.ocr_payload or {}
    stored = ReceiptData.from_payload(document)
    data = ReceiptData(
        items=items,
        subtotal=stored.subtotal,
        tax=stored.tax,
        total=stored.total,
        payment=stored.payment,
    )
    return Receipt(
        id=row.id,
        original_filename=row.original_filename,
        object_key=row.object_key,
        mime_type=row.mime_type,
        size_bytes=row.size_bytes,
        sha256=row.sha256,
        status=ReceiptStatus(row.status),
        data=data,
        engine=row.engine,
        precision=row.precision,
        resize_policy=row.resize_policy,
        version=row.version,
        error=row.error,
        ocr_payload=row.ocr_payload,
        artifacts=row.artifacts or {},
        created_at=row.created_at,
        updated_at=row.updated_at,
        completed_at=row.completed_at,
    )


def _apply_data(row: ReceiptORM, data: ReceiptData) -> None:
    row.items.clear()
    for index, item in enumerate(data.items):
        row.items.append(
            ReceiptItemORM(
                id=str(uuid4()),
                line_no=index,
                name=item.name,
                qty=item.qty,
                unit_price=_money(item.unit_price),
                amount=_money(item.amount),
            )
        )
    row.document = data.to_payload()


class SqlReceiptRepository:
    def __init__(self, session: Session):
        self.session = session

    def add(self, receipt: Receipt) -> None:
        row = ReceiptORM(
            id=receipt.id,
            original_filename=receipt.original_filename,
            object_key=receipt.object_key,
            mime_type=receipt.mime_type,
            size_bytes=receipt.size_bytes,
            sha256=receipt.sha256,
            status=receipt.status.value,
            engine=receipt.engine,
            precision=receipt.precision,
            resize_policy=receipt.resize_policy,
            version=receipt.version,
            error=receipt.error,
            ocr_payload=receipt.ocr_payload,
            document=receipt.data.to_payload(),
            artifacts=receipt.artifacts,
            created_at=receipt.created_at,
            updated_at=receipt.updated_at,
            completed_at=receipt.completed_at,
        )
        _apply_data(row, receipt.data)
        self.session.add(row)

    def get(self, receipt_id: str) -> Receipt | None:
        row = self.session.scalar(
            select(ReceiptORM)
            .options(selectinload(ReceiptORM.items))
            .where(ReceiptORM.id == receipt_id)
        )
        if row is None:
            return None
        return _to_receipt(row)

    def list(self, limit: int = 50, offset: int = 0) -> list[Receipt]:
        rows = self.session.scalars(
            select(ReceiptORM)
            .options(selectinload(ReceiptORM.items))
            .order_by(ReceiptORM.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()
        return [_to_receipt(row) for row in rows]

    def save(self, receipt: Receipt) -> None:
        row = self.session.get(ReceiptORM, receipt.id)
        if row is None:
            raise LookupError(f"Receipt {receipt.id} not found")
        row.status = receipt.status.value
        row.version = receipt.version
        row.error = receipt.error
        row.ocr_payload = receipt.ocr_payload
        row.document = receipt.data.to_payload()
        row.artifacts = receipt.artifacts
        row.updated_at = receipt.updated_at
        row.completed_at = receipt.completed_at
        _apply_data(row, receipt.data)
        self.session.add(row)

    def add_revision(self, receipt_id: str, version: int, payload: dict) -> None:
        self.session.add(
            ReceiptRevisionORM(
                id=str(uuid4()),
                receipt_id=receipt_id,
                version=version,
                payload=payload,
                created_at=datetime.now(UTC),
            )
        )

    def commit(self) -> None:
        self.session.commit()

    def rollback(self) -> None:
        self.session.rollback()


class SqlJobRepository:
    def __init__(self, session: Session):
        self.session = session

    def add(self, job: ProcessingJob) -> None:
        self.session.add(
            ProcessingJobORM(
                id=job.id,
                receipt_id=job.receipt_id,
                status=job.status.value,
                attempts=job.attempts,
                celery_task_id=job.celery_task_id,
                error=job.error,
                queued_at=job.queued_at,
                started_at=job.started_at,
                finished_at=job.finished_at,
            )
        )

    def get(self, job_id: str) -> ProcessingJob | None:
        row = self.session.get(ProcessingJobORM, job_id)
        return self._to_domain(row) if row else None

    def find_by_receipt(self, receipt_id: str) -> ProcessingJob | None:
        row = self.session.scalar(
            select(ProcessingJobORM)
            .where(ProcessingJobORM.receipt_id == receipt_id)
            .order_by(ProcessingJobORM.queued_at.desc())
        )
        return self._to_domain(row) if row else None

    def _to_domain(self, row: ProcessingJobORM) -> ProcessingJob:
        return ProcessingJob(
            id=row.id,
            receipt_id=row.receipt_id,
            status=JobStatus(row.status),
            attempts=row.attempts,
            celery_task_id=row.celery_task_id,
            error=row.error,
            queued_at=row.queued_at,
            started_at=row.started_at,
            finished_at=row.finished_at,
        )

    def save(self, job: ProcessingJob) -> None:
        row = self.session.get(ProcessingJobORM, job.id)
        if row is None:
            raise LookupError(f"Job {job.id} not found")
        row.status = job.status.value
        row.attempts = job.attempts
        row.celery_task_id = job.celery_task_id
        row.error = job.error
        row.started_at = job.started_at
        row.finished_at = job.finished_at
        self.session.add(row)

    def commit(self) -> None:
        self.session.commit()

    def rollback(self) -> None:
        self.session.rollback()


class SqlBenchmarkRepository:
    def __init__(self, session: Session):
        self.session = session

    def add_run(self, summary: BenchmarkSummary, rows: list[dict]) -> None:
        run = BenchmarkRunORM(
            id=summary.id,
            platform=summary.platform,
            arch=summary.arch,
            purpose=summary.purpose,
            status=summary.status,
            dataset=summary.dataset,
            metrics=summary.metrics,
            artifacts=summary.artifacts,
            created_at=datetime.fromisoformat(summary.created_at)
            if summary.created_at
            else datetime.now(UTC),
            finished_at=datetime.now(UTC),
        )
        for row in rows:
            run.rows.append(
                BenchmarkRowORM(
                    id=str(uuid4()),
                    profile=row["profile"],
                    resize_policy=row["resize_policy"],
                    status=row["status"],
                    metrics=row.get("metrics", {}),
                    error=row.get("error"),
                )
            )
        self.session.add(run)
        self.session.commit()

    def list_runs(self, limit: int = 20) -> list[BenchmarkSummary]:
        rows = self.session.scalars(
            select(BenchmarkRunORM).order_by(BenchmarkRunORM.created_at.desc()).limit(limit)
        ).all()
        return [self._to_summary(row) for row in rows]

    def get_run(self, run_id: str) -> BenchmarkSummary | None:
        row = self.session.get(BenchmarkRunORM, run_id)
        return self._to_summary(row) if row else None

    def _to_summary(self, row: BenchmarkRunORM) -> BenchmarkSummary:
        return BenchmarkSummary(
            id=row.id,
            platform=row.platform,
            arch=row.arch,
            purpose=row.purpose,
            status=row.status,
            dataset=row.dataset,
            created_at=row.created_at.isoformat(),
            metrics=row.metrics or {},
            artifacts=row.artifacts or {},
        )
