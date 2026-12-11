from __future__ import annotations

from receipts.domain.ports import OcrRequest, OcrResult
from receipts.infrastructure.ocr.resize import prepare_image


class MockOcrEngine:
    """Deterministic OCR result for UI tests and demos without model weights."""

    def process(self, request: OcrRequest) -> OcrResult:
        decision = prepare_image(
            request.image_path,
            request.output_dir / "working.png",
            request.profile.resize_policy,
        )
        payload = {
            "items": [
                {"name": "COFFEE", "qty": 2.0, "unit_price": 15000.0, "amount": 30000.0},
                {"name": "EGG TART", "qty": 1.0, "unit_price": 12000.0, "amount": 12000.0},
            ],
            "subtotal": 42000.0,
            "tax": 4200.0,
            "total": 46200.0,
            "payment": {"cash": 50000.0, "change": 3800.0, "card": None},
        }
        return OcrResult(
            payload=payload,
            artifacts={"working": str(request.output_dir / "working.png")},
            timings={"total_s": 0.0},
            engine="mock",
            precision=request.profile.precision,
            resize=decision.as_dict(),
            raw={"mock": True},
        )
