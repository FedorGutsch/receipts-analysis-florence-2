from __future__ import annotations

from receipts.config import Settings
from receipts.domain.ports import ObjectStorage
from receipts.infrastructure.storage.local import LocalObjectStorage
from receipts.infrastructure.storage.minio import MinioObjectStorage


def build_storage(settings: Settings) -> ObjectStorage:
    if settings.storage_backend == "minio":
        return MinioObjectStorage(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
            bucket=settings.minio_bucket_originals,
        )
    return LocalObjectStorage(settings.local_storage_dir)
