from __future__ import annotations

from receipts.config import Settings
from receipts.domain.ports import OcrEngine
from receipts.infrastructure.ocr.legacy_pytorch import LegacyPyTorchEngine
from receipts.infrastructure.ocr.mock import MockOcrEngine
from receipts.infrastructure.ocr.openvino import OpenVINOEngine


def build_ocr_engine(settings: Settings, engine: str | None = None) -> OcrEngine:
    selected = engine or settings.ocr_engine
    if selected == "pytorch":
        return LegacyPyTorchEngine(settings)
    if selected == "openvino":
        return OpenVINOEngine(settings)
    return MockOcrEngine()
