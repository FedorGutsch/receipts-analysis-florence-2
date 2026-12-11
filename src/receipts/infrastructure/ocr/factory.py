from __future__ import annotations

from receipts.config import Settings
from receipts.domain.ports import OcrEngine
from receipts.infrastructure.ocr.legacy_pytorch import LegacyPyTorchEngine
from receipts.infrastructure.ocr.openvino import OpenVINOEngine


def build_ocr_engine(settings: Settings, engine: str | None = None) -> OcrEngine:
    selected = engine or settings.ocr_engine
    if selected == "pytorch":
        return LegacyPyTorchEngine(settings)
    if selected == "openvino":
        return OpenVINOEngine(settings)
    raise ValueError(f"Unsupported OCR engine: {selected}")


class OcrEngineResolver:
    """Resolve the engine from the receipt, not from the worker default.

    A receipt can be uploaded with PyTorch or OpenVINO even when the process
    default is the other engine. The worker must honor the per-receipt choice.
    """

    def __init__(self, settings: Settings):
        self.settings = settings

    def resolve(self, engine: str) -> OcrEngine:
        return build_ocr_engine(self.settings, engine)
