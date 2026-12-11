from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


def parse_decimal(value: Any) -> Decimal | None:
    """Parse a form/legacy value without assuming one locale.

    Legacy payloads arrive as floats, so the common path is Decimal(str(value)).
    Text inputs are normalised: spaces and currency prefixes are removed, and
    the last comma/dot is treated as the decimal separator.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))

    text = str(value).strip().replace("\u00a0", " ").replace(" ", "")
    text = re.sub(r"(?i)^rp", "", text)
    text = re.sub(r"[^0-9,.\-+]", "", text)
    if not text or text in {"-", "+", ".", ","}:
        return None

    negative = text.startswith("-")
    text = text.lstrip("+-")
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        fraction = text.rsplit(",", 1)[-1]
        text = text.replace(",", "." if len(fraction) in (1, 2) else "")
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return -number if negative else number


@dataclass(frozen=True, slots=True)
class Money:
    amount: Decimal
    currency: str = "IDR"

    @classmethod
    def from_value(cls, value: Any, currency: str = "IDR") -> Money | None:
        amount = parse_decimal(value)
        return cls(amount, currency) if amount is not None else None

    def __add__(self, other: Money) -> Money:
        self._check_currency(other)
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other: Money) -> Money:
        self._check_currency(other)
        return Money(self.amount - other.amount, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.amount, self.currency)

    def __mul__(self, factor: Decimal | int) -> Money:
        return Money(self.amount * Decimal(factor), self.currency)

    def __lt__(self, other: Money) -> bool:
        self._check_currency(other)
        return self.amount < other.amount

    def __le__(self, other: Money) -> bool:
        self._check_currency(other)
        return self.amount <= other.amount

    def is_zero(self) -> bool:
        return self.amount == 0

    def _check_currency(self, other: Money) -> None:
        if self.currency != other.currency:
            raise ValueError(f"Currency mismatch: {self.currency} != {other.currency}")

    def as_float(self) -> float:
        return float(self.amount)

    def __str__(self) -> str:
        return f"{self.amount} {self.currency}"
