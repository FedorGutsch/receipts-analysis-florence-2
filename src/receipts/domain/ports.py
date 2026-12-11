from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .job import ProcessingJob
from .profile import InferenceProfile
from .receipt import Receipt


@dataclass(slots=True)
class OcrRequest:
    image_path: Path
    output_dir: Path
    profile: InferenceProfile
    max_new_tokens: int = 384


@dataclass(slots=True)
class OcrResult:
    payload: dict[str, Any]
    artifacts: dict[str, str] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    engine: str = "pytorch"
    precision: str = "fp32"
    resize: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class OcrEngine(Protocol):
    def process(self, request: OcrRequest) -> OcrResult: ...


@runtime_checkable
class OcrEngineResolver(Protocol):
    def resolve(self, engine: str) -> OcrEngine: ...


@runtime_checkable
class ObjectStorage(Protocol):
    def put_bytes(self, key: str, data: bytes, content_type: str) -> None: ...

    def get_bytes(self, key: str) -> bytes: ...

    def presigned_get(self, key: str, expires_seconds: int = 3600) -> str: ...

    def delete(self, key: str) -> None: ...


@runtime_checkable
class ReceiptRepository(Protocol):
    def add(self, receipt: Receipt) -> None: ...

    def get(self, receipt_id: str) -> Receipt | None: ...

    def list(self, limit: int = 50, offset: int = 0) -> list[Receipt]: ...

    def save(self, receipt: Receipt) -> None: ...

    def add_revision(self, receipt_id: str, version: int, payload: dict[str, Any]) -> None: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


@runtime_checkable
class JobRepository(Protocol):
    def add(self, job: ProcessingJob) -> None: ...

    def get(self, job_id: str) -> ProcessingJob | None: ...

    def find_by_receipt(self, receipt_id: str) -> ProcessingJob | None: ...

    def save(self, job: ProcessingJob) -> None: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


@runtime_checkable
class TaskQueue(Protocol):
    def enqueue(self, receipt_id: str, job_id: str, profile_key: str) -> str | None: ...


@dataclass(slots=True)
class BenchmarkSummary:
    id: str
    platform: str
    arch: str
    purpose: str
    status: str
    dataset: str
    created_at: str
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class BenchmarkRepository(Protocol):
    def add_run(self, summary: BenchmarkSummary, rows: list[dict[str, Any]]) -> None: ...

    def list_runs(self, limit: int = 20) -> list[BenchmarkSummary]: ...

    def get_run(self, run_id: str) -> BenchmarkSummary | None: ...
