from __future__ import annotations

from pathlib import Path

import pytest

from receipts.application.services import ProcessReceipt
from receipts.config import Settings
from receipts.domain.job import JobStatus, ProcessingJob
from receipts.domain.ports import OcrRequest, OcrResult
from receipts.domain.receipt import Receipt, ReceiptData, ReceiptStatus
from receipts.infrastructure.ocr.factory import build_ocr_engine


class FakeReceiptRepository:
    def __init__(self, receipt: Receipt):
        self.receipt = receipt
        self.saved = 0
        self.revisions: list[tuple[str, int, dict]] = []

    def get(self, receipt_id: str) -> Receipt | None:
        return self.receipt if receipt_id == self.receipt.id else None

    def save(self, receipt: Receipt) -> None:
        self.receipt = receipt
        self.saved += 1

    def add_revision(self, receipt_id: str, version: int, payload: dict) -> None:
        self.revisions.append((receipt_id, version, payload))

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


class FakeJobRepository:
    def __init__(self, job: ProcessingJob):
        self.job = job

    def get(self, job_id: str) -> ProcessingJob | None:
        return self.job if job_id == self.job.id else None

    def save(self, job: ProcessingJob) -> None:
        self.job = job

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass


class FakeStorage:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def put_bytes(self, key: str, data: bytes, content_type: str) -> None:
        self.objects[key] = data

    def get_bytes(self, key: str) -> bytes:
        return b"fake-image"

    def presigned_get(self, key: str, expires_seconds: int = 3600) -> str:
        return key

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)


class FakeEngine:
    def __init__(self, name: str):
        self.name = name
        self.request: OcrRequest | None = None

    def process(self, request: OcrRequest) -> OcrResult:
        self.request = request
        return OcrResult(
            payload={
                "items": [{"name": "REAL", "qty": 1.0, "unit_price": 1000.0, "amount": 1000.0}],
                "subtotal": 1000.0,
                "tax": 0.0,
                "total": 1000.0,
                "payment": {"cash": 1000.0, "change": 0.0, "card": None},
            },
            artifacts={},
            timings={"total_s": 0.0},
            engine=self.name,
            precision=request.profile.precision,
            resize={"policy": request.profile.resize_policy},
        )


class FakeResolver:
    def __init__(self):
        self.calls: list[str] = []
        self.engines: dict[str, FakeEngine] = {}

    def resolve(self, engine: str) -> FakeEngine:
        self.calls.append(engine)
        return self.engines.setdefault(engine, FakeEngine(engine))


def test_worker_uses_engine_selected_on_receipt_not_global_default(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        local_storage_dir=tmp_path / "storage",
        ocr_engine="pytorch",
        celery_task_always_eager=True,
    )
    receipt = Receipt(
        id="r1",
        original_filename="receipt.jpg",
        object_key="receipts/r1/original.jpg",
        mime_type="image/jpeg",
        size_bytes=10,
        sha256="x",
        status=ReceiptStatus.QUEUED,
        data=ReceiptData(),
        engine="pytorch",
        precision="fp32",
        resize_policy="fixed",
    )
    job = ProcessingJob(id="j1", receipt_id="r1")
    receipts = FakeReceiptRepository(receipt)
    jobs = FakeJobRepository(job)
    storage = FakeStorage()
    resolver = FakeResolver()

    ProcessReceipt(settings, receipts, jobs, storage, resolver).execute("r1", "j1")

    assert resolver.calls == ["pytorch"]
    assert resolver.engines["pytorch"].request is not None
    assert resolver.engines["pytorch"].request.profile.engine == "pytorch"
    assert receipts.receipt.status == ReceiptStatus.COMPLETED
    assert jobs.job.status == JobStatus.COMPLETED
    assert receipts.receipt.data.items[0].name == "REAL"
    assert "receipts/r1/artifacts/result.json" in storage.objects


def test_unknown_engine_is_rejected(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        local_storage_dir=tmp_path / "storage",
        ocr_engine="pytorch",
    )
    with pytest.raises(ValueError, match="Unsupported OCR engine"):
        build_ocr_engine(settings, "bogus")
    with pytest.raises(ValueError, match="Unsupported OCR engine"):
        build_ocr_engine(settings, "mock")
