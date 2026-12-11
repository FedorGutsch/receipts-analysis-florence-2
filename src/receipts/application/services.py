from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from pathlib import Path
from uuid import uuid4

from receipts.config import Settings
from receipts.domain.errors import NotFoundError, OcrError, ValidationError
from receipts.domain.job import ProcessingJob
from receipts.domain.ports import (
    JobRepository,
    ObjectStorage,
    OcrEngineResolver,
    OcrRequest,
    ReceiptRepository,
    TaskQueue,
)
from receipts.domain.profile import InferenceProfile
from receipts.domain.receipt import Receipt, ReceiptData, ReceiptStatus

logger = logging.getLogger(__name__)

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class SubmitReceipt:
    def __init__(
        self,
        settings: Settings,
        receipts: ReceiptRepository,
        jobs: JobRepository,
        storage: ObjectStorage,
        queue: TaskQueue,
    ):
        self.settings = settings
        self.receipts = receipts
        self.jobs = jobs
        self.storage = storage
        self.queue = queue

    def execute(
        self,
        filename: str,
        content: bytes,
        content_type: str,
        profile: InferenceProfile,
    ) -> tuple[str, str]:
        if len(content) > self.settings.max_upload_mb * 1024 * 1024:
            raise ValidationError(f"File is larger than {self.settings.max_upload_mb} MB")
        if not content_type.startswith("image/"):
            raise ValidationError("Only image uploads are supported")
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise ValidationError(f"Unsupported image extension: {suffix or 'none'}")

        receipt_id = str(uuid4())
        job_id = str(uuid4())
        object_key = f"receipts/{receipt_id}/original{suffix}"
        self.storage.put_bytes(object_key, content, content_type)

        receipt = Receipt(
            id=receipt_id,
            original_filename=Path(filename).name,
            object_key=object_key,
            mime_type=content_type,
            size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            status=ReceiptStatus.UPLOADED,
            data=ReceiptData(),
            engine=profile.engine,
            precision=profile.precision,
            resize_policy=profile.resize_policy,
        )
        receipt.move_to_queue()
        job = ProcessingJob(id=job_id, receipt_id=receipt_id)
        self.receipts.add(receipt)
        self.jobs.add(job)
        self.receipts.commit()
        try:
            task_id = self.queue.enqueue(receipt_id, job_id, profile.key)
            if task_id:
                # In eager mode the task may already have completed and
                # updated the job in another session. Re-read before saving
                # the task id so we do not overwrite status/attempts.
                stored_job = self.jobs.find_by_receipt(receipt_id) or job
                stored_job.celery_task_id = task_id
                self.jobs.save(stored_job)
                self.jobs.commit()
        except Exception as exc:
            logger.exception("Could not enqueue receipt %s", receipt_id)
            receipt.fail(f"Could not enqueue OCR job: {exc}")
            job.fail(str(exc))
            self.receipts.save(receipt)
            self.jobs.save(job)
            self.receipts.commit()
            raise OcrError("Could not enqueue OCR job") from exc
        return receipt_id, job_id


class ProcessReceipt:
    def __init__(
        self,
        settings: Settings,
        receipts: ReceiptRepository,
        jobs: JobRepository,
        storage: ObjectStorage,
        engine_resolver: OcrEngineResolver,
    ):
        self.settings = settings
        self.receipts = receipts
        self.jobs = jobs
        self.storage = storage
        self.engine_resolver = engine_resolver

    def execute(self, receipt_id: str, job_id: str) -> None:
        receipt = self.receipts.get(receipt_id)
        job = self.jobs.get(job_id)
        if receipt is None:
            raise NotFoundError(f"Receipt {receipt_id} not found")
        if job is None:
            raise NotFoundError(f"Job {job_id} not found")
        if receipt.status == ReceiptStatus.COMPLETED:
            return

        try:
            receipt.start_processing()
            job.start()
            self.receipts.save(receipt)
            self.jobs.save(job)
            self.receipts.commit()

            original = self.storage.get_bytes(receipt.object_key)
            suffix = Path(receipt.original_filename).suffix or ".jpg"
            with tempfile.TemporaryDirectory(prefix=f"receipt-{receipt_id[:8]}-") as tmp:
                tmp_path = Path(tmp)
                source = tmp_path / f"source{suffix}"
                source.write_bytes(original)
                output_dir = tmp_path / "output"
                output_dir.mkdir(parents=True)
                profile = InferenceProfile(
                    engine=receipt.engine,
                    precision=receipt.precision,
                    resize_policy=receipt.resize_policy,
                )
                engine = self.engine_resolver.resolve(receipt.engine)
                result = engine.process(
                    OcrRequest(
                        image_path=source,
                        output_dir=output_dir,
                        profile=profile,
                        max_new_tokens=self.settings.max_new_tokens,
                    )
                )
                if result.engine != receipt.engine:
                    raise OcrError(
                        f"OCR engine mismatch: receipt={receipt.engine}, result={result.engine}"
                    )
                data = ReceiptData.from_payload(result.payload)
                artifacts = self._upload_artifacts(receipt_id, result, output_dir)
                receipt.complete(data, result.payload, artifacts)
                job.complete()
                self.receipts.save(receipt)
                self.jobs.save(job)
                self.receipts.commit()
        except Exception as exc:
            logger.exception("Receipt %s processing failed", receipt_id)
            self.receipts.rollback()
            self.jobs.rollback()
            receipt = self.receipts.get(receipt_id)
            job = self.jobs.get(job_id)
            if receipt is not None:
                receipt.fail(str(exc))
                self.receipts.save(receipt)
            if job is not None:
                job.fail(str(exc))
                self.jobs.save(job)
            self.receipts.commit()
            raise

    def _upload_artifacts(self, receipt_id: str, result, output_dir: Path) -> dict[str, str]:
        artifacts: dict[str, str] = {}
        for kind, local_path in result.artifacts.items():
            path = Path(local_path)
            if not path.is_file():
                continue
            suffix = path.suffix or ".bin"
            key = f"receipts/{receipt_id}/artifacts/{kind}{suffix}"
            content_type = "image/png" if suffix.lower() == ".png" else "application/octet-stream"
            self.storage.put_bytes(key, path.read_bytes(), content_type)
            artifacts[kind] = key
        result_json = output_dir / "result.json"
        result_json.write_text(
            json.dumps(
                {
                    "output": result.payload,
                    "timings": result.timings,
                    "resize": result.resize,
                    "engine": result.engine,
                    "precision": result.precision,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        key = f"receipts/{receipt_id}/artifacts/result.json"
        self.storage.put_bytes(key, result_json.read_bytes(), "application/json")
        artifacts["result_json"] = key
        return artifacts


class UpdateReceipt:
    def __init__(self, receipts: ReceiptRepository):
        self.receipts = receipts

    def execute(self, receipt_id: str, data: ReceiptData, expected_version: int) -> None:
        receipt = self.receipts.get(receipt_id)
        if receipt is None:
            raise NotFoundError(f"Receipt {receipt_id} not found")
        previous = receipt.data.to_payload()
        previous_version = receipt.version
        try:
            receipt.apply_edit(data, expected_version)
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        self.receipts.save(receipt)
        self.receipts.add_revision(receipt.id, previous_version, previous)
        self.receipts.add_revision(receipt.id, receipt.version, receipt.data.to_payload())
        self.receipts.commit()


class GetReceipt:
    def __init__(self, receipts: ReceiptRepository, jobs: JobRepository):
        self.receipts = receipts
        self.jobs = jobs

    def execute(self, receipt_id: str) -> tuple[Receipt, ProcessingJob | None]:
        receipt = self.receipts.get(receipt_id)
        if receipt is None:
            raise NotFoundError(f"Receipt {receipt_id} not found")
        return receipt, self.jobs.find_by_receipt(receipt_id)


class ListReceipts:
    def __init__(self, receipts: ReceiptRepository):
        self.receipts = receipts

    def execute(self, limit: int = 50) -> list[Receipt]:
        return self.receipts.list(limit=limit)
