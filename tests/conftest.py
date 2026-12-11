from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="receipts-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["STORAGE_BACKEND"] = "local"
os.environ["LOCAL_STORAGE_DIR"] = str(_TMP / "storage")
os.environ["CELERY_TASK_ALWAYS_EAGER"] = "true"
os.environ["OCR_ENGINE"] = "mock"
os.environ["RESIZE_POLICY"] = "adaptive"

from fastapi.testclient import TestClient  # noqa: E402

from receipts.presentation.web.app import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def sample_image() -> bytes:
    path = Path(__file__).resolve().parents[1] / "legacy" / "cord" / "test" / "images" / "0001.jpg"
    return path.read_bytes()
