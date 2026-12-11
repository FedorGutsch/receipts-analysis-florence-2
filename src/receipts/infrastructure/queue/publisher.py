from __future__ import annotations

from receipts.infrastructure.queue.tasks import process_receipt_task


class CeleryTaskQueue:
    def enqueue(self, receipt_id: str, job_id: str, profile_key: str) -> str | None:
        result = process_receipt_task.apply_async(
            args=[receipt_id, job_id],
            queue="ocr",
        )
        return getattr(result, "id", None)
