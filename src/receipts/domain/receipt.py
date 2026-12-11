from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from .money import Money, parse_decimal


class ReceiptStatus(StrEnum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ReceiptItem:
    name: str
    qty: Decimal | None = None
    unit_price: Money | None = None
    amount: Money | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> ReceiptItem:
        return cls(
            name=str(payload.get("name") or "").strip(),
            qty=parse_decimal(payload.get("qty")),
            unit_price=Money.from_value(payload.get("unit_price")),
            amount=Money.from_value(payload.get("amount")),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "qty": float(self.qty) if self.qty is not None else None,
            "unit_price": self.unit_price.as_float() if self.unit_price else None,
            "amount": self.amount.as_float() if self.amount else None,
        }


@dataclass(frozen=True, slots=True)
class Payment:
    cash: Money | None = None
    change: Money | None = None
    card: Money | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> Payment:
        payload = payload or {}
        return cls(
            cash=Money.from_value(payload.get("cash")),
            change=Money.from_value(payload.get("change")),
            card=Money.from_value(payload.get("card")),
        )

    def to_payload(self) -> dict[str, float | None]:
        return {
            "cash": self.cash.as_float() if self.cash else None,
            "change": self.change.as_float() if self.change else None,
            "card": self.card.as_float() if self.card else None,
        }


@dataclass(frozen=True, slots=True)
class ReceiptData:
    items: tuple[ReceiptItem, ...] = ()
    subtotal: Money | None = None
    tax: Money | None = None
    total: Money | None = None
    payment: Payment = field(default_factory=Payment)

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> ReceiptData:
        payload = payload or {}
        raw_items = payload.get("items") or []
        if isinstance(raw_items, dict):
            raw_items = [raw_items]
        return cls(
            items=tuple(
                ReceiptItem.from_payload(item) for item in raw_items if isinstance(item, dict)
            ),
            subtotal=Money.from_value(payload.get("subtotal")),
            tax=Money.from_value(payload.get("tax")),
            total=Money.from_value(payload.get("total")),
            payment=Payment.from_payload(payload.get("payment")),
        )

    @classmethod
    def from_form(cls, form: Any) -> ReceiptData:
        names = form.getlist("item_name")
        qtys = form.getlist("item_qty")
        unit_prices = form.getlist("item_unit_price")
        amounts = form.getlist("item_amount")
        items: list[ReceiptItem] = []
        for index, name in enumerate(names):
            name = str(name or "").strip()
            qty = parse_decimal(qtys[index] if index < len(qtys) else None)
            unit_price = Money.from_value(unit_prices[index] if index < len(unit_prices) else None)
            amount = Money.from_value(amounts[index] if index < len(amounts) else None)
            if not name and qty is None and unit_price is None and amount is None:
                continue
            items.append(ReceiptItem(name=name, qty=qty, unit_price=unit_price, amount=amount))
        payment = Payment(
            cash=Money.from_value(form.get("payment_cash")),
            change=Money.from_value(form.get("payment_change")),
            card=Money.from_value(form.get("payment_card")),
        )
        return cls(
            items=tuple(items),
            subtotal=Money.from_value(form.get("subtotal")),
            tax=Money.from_value(form.get("tax")),
            total=Money.from_value(form.get("total")),
            payment=payment,
        )

    def item_sum(self) -> Money:
        total = Money.from_value(0)
        assert total is not None
        for item in self.items:
            if item.amount is not None:
                total = total + item.amount
        return total

    def to_payload(self) -> dict[str, Any]:
        return {
            "items": [item.to_payload() for item in self.items],
            "subtotal": self.subtotal.as_float() if self.subtotal else None,
            "tax": self.tax.as_float() if self.tax else None,
            "total": self.total.as_float() if self.total else None,
            "payment": self.payment.to_payload(),
        }

    def replace_items(self, items: Iterable[ReceiptItem]) -> ReceiptData:
        return replace(self, items=tuple(items))


@dataclass(slots=True)
class Receipt:
    id: str
    original_filename: str
    object_key: str
    mime_type: str
    size_bytes: int
    sha256: str
    status: ReceiptStatus
    data: ReceiptData
    engine: str
    precision: str
    resize_policy: str
    version: int = 1
    error: str | None = None
    ocr_payload: dict[str, Any] | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None

    @property
    def is_finished(self) -> bool:
        return self.status in {ReceiptStatus.COMPLETED, ReceiptStatus.FAILED}

    def start_processing(self) -> None:
        if self.status not in {ReceiptStatus.UPLOADED, ReceiptStatus.QUEUED, ReceiptStatus.FAILED}:
            raise ValueError(f"Cannot start processing from {self.status}")
        self.status = ReceiptStatus.PROCESSING
        self.error = None
        self.updated_at = datetime.now(UTC)

    def complete(
        self, data: ReceiptData, payload: dict[str, Any], artifacts: dict[str, str]
    ) -> None:
        if self.status != ReceiptStatus.PROCESSING:
            raise ValueError(f"Cannot complete from {self.status}")
        self.data = data
        self.ocr_payload = payload
        self.artifacts = artifacts
        self.status = ReceiptStatus.COMPLETED
        self.error = None
        self.completed_at = datetime.now(UTC)
        self.updated_at = self.completed_at

    def fail(self, error: str) -> None:
        self.status = ReceiptStatus.FAILED
        self.error = error
        self.updated_at = datetime.now(UTC)

    def apply_edit(self, data: ReceiptData, expected_version: int) -> None:
        if expected_version != self.version:
            raise ValueError("Receipt was changed by someone else; reload and try again")
        self.data = data
        self.version += 1
        self.updated_at = datetime.now(UTC)

    def move_to_queue(self) -> None:
        if self.status == ReceiptStatus.UPLOADED:
            self.status = ReceiptStatus.QUEUED
            self.updated_at = datetime.now(UTC)

    def export_payload(self) -> dict[str, Any]:
        return {
            "receipt_id": self.id,
            "status": self.status.value,
            "engine": self.engine,
            "precision": self.precision,
            "resize_policy": self.resize_policy,
            "version": self.version,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            **self.data.to_payload(),
        }
