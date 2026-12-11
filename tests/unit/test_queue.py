from __future__ import annotations

import receipts.infrastructure.queue.publisher as publisher
from receipts.infrastructure.queue.publisher import CeleryTaskQueue


class FakeResult:
    id = "task-1"


def test_enqueue_publishes_to_ocr_queue(monkeypatch):
    calls = {}

    def fake_apply_async(args, queue):
        calls["args"] = args
        calls["queue"] = queue
        return FakeResult()

    monkeypatch.setattr(publisher.process_receipt_task, "apply_async", fake_apply_async)
    task_id = CeleryTaskQueue().enqueue("receipt-1", "job-1", "pytorch-fp32")
    assert task_id == "task-1"
    assert calls == {"args": ["receipt-1", "job-1"], "queue": "ocr"}
