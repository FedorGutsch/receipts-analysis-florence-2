from __future__ import annotations

import io
from datetime import timedelta

from minio import Minio
from minio.error import S3Error

from receipts.domain.errors import StorageError


class MinioObjectStorage:
    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        secure: bool,
        bucket: str,
    ):
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )
        self.bucket = bucket
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def put_bytes(self, key: str, data: bytes, content_type: str) -> None:
        try:
            self.client.put_object(
                self.bucket,
                key,
                io.BytesIO(data),
                length=len(data),
                content_type=content_type,
            )
        except S3Error as exc:
            raise StorageError(f"MinIO put failed: {exc}") from exc

    def get_bytes(self, key: str) -> bytes:
        response = None
        try:
            response = self.client.get_object(self.bucket, key)
            return response.read()
        except S3Error as exc:
            raise StorageError(f"MinIO get failed: {exc}") from exc
        finally:
            if response is not None:
                response.close()
                response.release_conn()

    def presigned_get(self, key: str, expires_seconds: int = 3600) -> str:
        try:
            return self.client.presigned_get_object(
                self.bucket, key, expires=timedelta(seconds=expires_seconds)
            )
        except S3Error as exc:
            raise StorageError(f"MinIO presign failed: {exc}") from exc

    def delete(self, key: str) -> None:
        try:
            self.client.remove_object(self.bucket, key)
        except S3Error as exc:
            raise StorageError(f"MinIO delete failed: {exc}") from exc
