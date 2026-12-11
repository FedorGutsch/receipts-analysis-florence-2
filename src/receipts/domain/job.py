from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(slots=True)
class ProcessingJob:
    id: str
    receipt_id: str
    status: JobStatus = JobStatus.QUEUED
    attempts: int = 0
    celery_task_id: str | None = None
    error: str | None = None
    queued_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None

    def start(self) -> None:
        if self.status not in {JobStatus.QUEUED, JobStatus.FAILED}:
            raise ValueError(f"Cannot start job from {self.status}")
        self.status = JobStatus.PROCESSING
        self.attempts += 1
        self.started_at = datetime.now(UTC)
        self.error = None

    def complete(self) -> None:
        self.status = JobStatus.COMPLETED
        self.finished_at = datetime.now(UTC)

    def fail(self, error: str) -> None:
        self.status = JobStatus.FAILED
        self.error = error
        self.finished_at = datetime.now(UTC)
