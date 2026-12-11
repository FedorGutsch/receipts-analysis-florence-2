from __future__ import annotations

from receipts.domain.ports import OcrRequest, OcrResult


class FakeOcrEngine:
    """Fast test double; never imported by production code."""

    def __init__(self, engine: str):
        self.engine = engine

    def process(self, request: OcrRequest) -> OcrResult:
        return OcrResult(
            payload={
                "items": [
                    {"name": "COFFEE", "qty": 2.0, "unit_price": 15000.0, "amount": 30000.0},
                    {"name": "EGG TART", "qty": 1.0, "unit_price": 12000.0, "amount": 12000.0},
                ],
                "subtotal": 42000.0,
                "tax": 4200.0,
                "total": 46200.0,
                "payment": {"cash": 50000.0, "change": 3800.0, "card": None},
            },
            artifacts={},
            timings={"total_s": 0.0},
            engine=self.engine,
            precision=request.profile.precision,
            resize={"policy": request.profile.resize_policy, "fake": True},
        )


def fake_build_ocr_engine(settings, engine: str | None = None) -> FakeOcrEngine:
    return FakeOcrEngine(engine or settings.ocr_engine)
