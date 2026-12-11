from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
LEGACY_ROOT = BASE_DIR / "legacy"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Receipts Analysis"
    secret_key: str = "change-me"
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'receipts.db').as_posix()}"

    storage_backend: Literal["local", "minio"] = "local"
    local_storage_dir: Path = BASE_DIR / "data" / "storage"
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_secure: bool = False
    minio_bucket_originals: str = "receipt-originals"
    minio_bucket_artifacts: str = "receipt-artifacts"

    celery_broker_url: str = "amqp://guest:guest@localhost:5672//"
    celery_task_always_eager: bool = True

    ocr_engine: Literal["mock", "pytorch", "openvino"] = "mock"
    ocr_precision: str = "fp32"
    resize_policy: Literal["fixed", "adaptive"] = "adaptive"
    max_new_tokens: int = 384
    max_upload_mb: int = 20

    legacy_python: Path = LEGACY_ROOT / ".venv" / "bin" / "python"
    florence_python: Path = LEGACY_ROOT / ".venv_florence" / "bin" / "python"
    openvino_python: Path = BASE_DIR / ".venv_openvino" / "bin" / "python"
    openvino_model_dir: Path = BASE_DIR / "models" / "ov" / "florence2-base-ft"

    benchmark_results_dir: Path = BASE_DIR / "benchmarks" / "results"
    benchmark_timeout_s: int = 1800
    ocr_timeout_s: int = 1800
    worker_threads: int = Field(default=4, ge=1, le=64)

    def ensure_dirs(self) -> None:
        self.local_storage_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark_results_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            db_path = Path(self.database_url.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
