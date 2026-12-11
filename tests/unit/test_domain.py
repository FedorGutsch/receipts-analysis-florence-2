from decimal import Decimal

import pytest

from receipts.domain.money import Money, parse_decimal
from receipts.domain.receipt import Receipt, ReceiptData, ReceiptItem, ReceiptStatus


def test_money_parsing_handles_legacy_formats():
    assert parse_decimal("82,000") == Decimal("82000")
    assert parse_decimal("60.000") == Decimal("60.000")
    assert parse_decimal("5.455") == Decimal("5.455")
    assert Money.from_value("82,000").amount == Decimal("82000")


def test_receipt_edit_increments_version_and_rejects_stale_write():
    receipt = Receipt(
        id="r1",
        original_filename="a.jpg",
        object_key="receipts/r1/original.jpg",
        mime_type="image/jpeg",
        size_bytes=1,
        sha256="x",
        status=ReceiptStatus.COMPLETED,
        data=ReceiptData(items=(ReceiptItem(name="A", amount=Money(Decimal("10"))),)),
        engine="pytorch",
        precision="fp32",
        resize_policy="adaptive",
    )
    edited = ReceiptData(items=(ReceiptItem(name="B", amount=Money(Decimal("20"))),))
    receipt.apply_edit(edited, expected_version=1)
    assert receipt.version == 2
    assert receipt.data.items[0].name == "B"
    with pytest.raises(ValueError):
        receipt.apply_edit(edited, expected_version=1)


def test_receipt_completion_requires_processing_state():
    receipt = Receipt(
        id="r2",
        original_filename="a.jpg",
        object_key="k",
        mime_type="image/jpeg",
        size_bytes=1,
        sha256="x",
        status=ReceiptStatus.QUEUED,
        data=ReceiptData(),
        engine="pytorch",
        precision="fp32",
        resize_policy="adaptive",
    )
    receipt.start_processing()
    receipt.complete(ReceiptData(), {"items": []}, {})
    assert receipt.status == ReceiptStatus.COMPLETED
    assert receipt.completed_at is not None
