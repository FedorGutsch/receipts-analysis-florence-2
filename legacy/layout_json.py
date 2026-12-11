"""Layout-aware receipt serialization and a small heuristic parser.

Florence gives text + quads. The layout layer turns those boxes into rows and
cells, then serializes them with x/y positions. This is the difference between
"OCR text" (position lost) and "layout text" (position preserved).

The heuristic parser is intentionally simple: it is the zero-model baseline for
the Florence -> layout -> JSON experiment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from cord_bench import close_number, norm_text, parse_number
from receipt_viz import (
    KEYWORDS,
    Box,
    Column,
    Row,
    _fuzzy_match,
    _is_number,
    boxes_to_rows,
    detect_columns,
    table_bbox,
)

NUM_RE = re.compile(r"^\d[\d.,]*$")


def is_number_cell(text: str) -> bool:
    """True only for a numeric cell, not for 'Kupon 15' or 'TOTAL 91000'."""
    value = str(text).strip().lower()
    value = value.replace("rp", "").replace("@", "").replace(" ", "")
    value = re.sub(r"(?<=\d)x$", "", value)
    value = re.sub(r"^x(?=\d)", "", value)
    return bool(re.fullmatch(r"[-+]?\d[\d.,]*", value))


def numbers_in_text(text: str) -> list[float]:
    # OCR often inserts a space after the thousands separator: "111, 000".
    text = re.sub(r"([,.])\s+(\d)", r"\1\2", str(text))
    values = []
    for token in re.findall(r"[-+]?\d[\d.,]*", text):
        parsed = parse_number(token)
        if parsed is not None:
            values.append(parsed)
    return values


@dataclass
class Cell:
    text: str
    bbox: tuple[float, float, float, float]
    role: str = "other"
    category: str | None = None

    @property
    def x1(self) -> float:
        return self.bbox[0]

    @property
    def x2(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[1]

    @property
    def y2(self) -> float:
        return self.bbox[3]


@dataclass
class LayoutRow:
    row_id: int
    bbox: tuple[float, float, float, float]
    cells: list[Cell] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(cell.text for cell in sorted(self.cells, key=lambda c: c.x1))


@dataclass
class Layout:
    width: int
    height: int
    rows: list[LayoutRow]
    columns: list[Column]
    table_bbox: tuple[float, float, float, float] | None


def _to_box(item: dict[str, Any] | Box) -> Box:
    if isinstance(item, Box):
        return item
    quad = None
    if item.get("quad"):
        q = item["quad"]
        quad = list(zip(q[0::2], q[1::2]))
    text = str(item.get("text", ""))
    role = "amount" if any(ch.isdigit() for ch in text) else "name"
    return Box(
        text=text,
        bbox=tuple(float(v) for v in item["bbox"]),
        role=role,
        quad=quad,
        source="florence",
    )


def from_florence_boxes(boxes: Iterable[dict[str, Any] | Box], width: int, height: int) -> Layout:
    vboxes = [_to_box(b) for b in boxes]
    rows = boxes_to_rows(vboxes)
    columns = detect_columns(rows, width)
    table = table_bbox(rows, vboxes)

    layout_rows: list[LayoutRow] = []
    for row_id, row in enumerate(rows):
        cells: list[Cell] = []
        for box in sorted(row.boxes, key=lambda b: b.bbox[0]):
            role = "amount" if is_number_cell(box.text) else "name"
            if is_number_cell(box.text) and columns:
                nearest = min(columns, key=lambda c: abs(c.x_center - box.bbox[2]))
                if nearest.role in {"amount", "unit_price", "qty", "code"}:
                    role = nearest.role
            cells.append(Cell(text=box.text, bbox=box.bbox, role=role, category=box.category))
        layout_rows.append(LayoutRow(row_id=row_id, bbox=row.bbox, cells=cells))

    return Layout(width=width, height=height, rows=layout_rows, columns=columns, table_bbox=table)


def serialize_plain(layout: Layout) -> str:
    return "\n".join(row.text for row in layout.rows)


def serialize_layout(layout: Layout) -> str:
    """Compact layout text: row id + cells with normalized x positions."""
    lines: list[str] = []
    for row in layout.rows:
        parts = []
        for cell in sorted(row.cells, key=lambda c: c.x1):
            x = round(cell.x1 / max(1, layout.width), 2)
            parts.append(f"[x={x:.2f}] {cell.text}")
        lines.append(f"r{row.row_id}: " + " | ".join(parts))
    return "\n".join(lines)


ALIASES: dict[str, list[str]] = {
    "discount": ["disc", "discount", "potongan"],
    "subtotal": ["subtotal", "sub total", "sub-total", "subttl", "sub ttl", "sub tota", "subt", "bub tstal", "bub total", "tstal", "dpp"],
    "tax": ["tax", "ppn", "pb1", "pb 1", "pb-1", "pbi", "pajak", "vat"],
    "cash": ["cash", "tunai", "bayar", "cashier", "casa", "casn"],
    "change": ["change", "kembali", "kembalian", "kombalian"],
    "card": ["card", "credit", "debit", "kredit", "kartu", "edc"],
    "total": ["total", "jumlah", "grand total"],
}


def _has_alias(text: str, role: str) -> bool:
    normalized = norm_text(text)
    for alias in ALIASES[role]:
        if alias in normalized:
            return True
        if _fuzzy_match(normalized, [alias], threshold=0.88):
            return True
    return False


def _row_keyword(row: LayoutRow) -> str | None:
    text = norm_text(row.text)
    if len(text) < 3:
        return None
    if _has_alias(text, "discount"):
        return "discount"
    if _has_alias(text, "subtotal"):
        return "subtotal"
    if _has_alias(text, "tax"):
        return "tax"
    # "TOTAL ITEMS 1" is a counter, not the paid total. But CORD can put
    # "TOTAL 60.000 (Qty 2.00" on one line; if it also contains a real amount,
    # keep it as a total row.
    if ("total" in text or "jumlah" in text) and ("item" in text or "qty" in text):
        values = numbers_in_text(text)
        return "total" if len(values) >= 2 and max(values) >= 10 else "qty_counter"
    if ("item" in text or "qty" in text) and "total" not in text:
        values = numbers_in_text(text)
        if not values or (len(values) == 1 and max(values) <= 100):
            return "qty_counter"
    if _has_alias(text, "cash"):
        return "cash"
    if _has_alias(text, "change"):
        return "change"
    if _has_alias(text, "card"):
        return "card"
    if _has_alias(text, "total"):
        return "total"
    return None


def _numeric_cells(row: LayoutRow) -> list[Cell]:
    return [cell for cell in sorted(row.cells, key=lambda c: c.x1) if is_number_cell(cell.text)]


def _row_amount(row: LayoutRow, keyword: str) -> float | None:
    values = numbers_in_text(row.text)
    values.extend(parse_number(cell.text) for cell in _numeric_cells(row))
    values = [value for value in values if value is not None]
    if not values:
        return None
    # Totals with a trailing qty counter can have the qty as the last number
    # ("TOTAL 60.000 (Qty 2.00"), so use the largest amount there. Payment and
    # tax rows usually end with the actual amount ("EDC ... 60.000").
    if keyword == "total":
        return max(values)
    positive = [value for value in values if value > 0]
    return positive[-1] if positive else values[-1]


def enrich_items_from_layout(pred: dict[str, Any] | None, layout: Layout) -> dict[str, Any] | None:
    """Fill missing item amounts/qty from the matching layout row.

    A small text parser often recognizes the item name but drops the amount
    column. The layout layer already knows which number is on the same row;
    this is a deterministic, explainable repair step.
    """
    if not isinstance(pred, dict):
        return None
    from difflib import SequenceMatcher

    result = dict(pred)
    items = []
    for item in pred.get("items") or []:
        if not isinstance(item, dict):
            continue
        item = dict(item)
        name = norm_text(item.get("name"))
        best_row = None
        best_score = 0.0
        for row in layout.rows:
            row_norm = norm_text(row.text)
            if not row_norm or not name:
                continue
            score = SequenceMatcher(None, name, row_norm).ratio()
            if name in row_norm:
                score = max(score, 0.95)
            if score > best_score:
                best_row, best_score = row, score
        if best_row is not None and best_score >= 0.55:
            numbers = _numeric_cells(best_row)
            if numbers:
                amount_cell = max(numbers, key=lambda c: c.x2)
                amount = parse_number(amount_cell.text)
                if item.get("amount") is None and amount is not None:
                    item["amount"] = amount
                for cell in numbers:
                    if cell is amount_cell:
                        continue
                    value = parse_number(cell.text)
                    if value is not None and value <= 100 and float(value).is_integer():
                        if item.get("qty") is None:
                            item["qty"] = value
                        break
        items.append(item)
    result["items"] = items
    return result


def _amount_threshold(layout: Layout) -> float:
    amount_columns = [c for c in layout.columns if c.role == "amount"]
    if amount_columns:
        return min(c.x_center for c in amount_columns) - 0.10 * layout.width
    return 0.45 * layout.width


def _gap_ok(previous: list[Cell], row: LayoutRow) -> bool:
    if not previous:
        return True
    prev_y2 = max(cell.y2 for cell in previous)
    height = max(12.0, max(cell.y2 - cell.y1 for cell in previous))
    return row.bbox[1] - prev_y2 <= max(30.0, 1.5 * height)


def _item_groups(layout: Layout) -> list[list[Cell]]:
    """Merge 'name-only' rows with adjacent qty/price-only rows.

    CORD receipts often split an item over two lines: name/code on one line,
    qty + price on the next. Rightmost numeric is the price, never qty.
    """
    threshold = _amount_threshold(layout)
    groups: list[list[Cell]] = []
    pending_text: list[Cell] = []
    pending_numbers: list[Cell] = []

    for row in layout.rows:
        keyword = _row_keyword(row)
        if keyword is not None:
            pending_text, pending_numbers = [], []
            continue
        text_cells = [c for c in row.cells if not is_number_cell(c.text)]
        number_cells = [c for c in row.cells if is_number_cell(c.text)]
        price_cells = [c for c in number_cells if c.x2 >= threshold]

        if text_cells and price_cells:
            if _gap_ok(pending_text + pending_numbers, row):
                groups.append(pending_text + pending_numbers + row.cells)
            else:
                groups.append(row.cells)
            pending_text, pending_numbers = [], []
        elif text_cells:
            if pending_numbers and _gap_ok(pending_numbers, row):
                groups.append(text_cells + pending_numbers)
                pending_text, pending_numbers = [], []
            else:
                pending_text = text_cells
                pending_numbers = []
        elif number_cells:
            if pending_text and _gap_ok(pending_text, row):
                groups.append(pending_text + number_cells)
                pending_text, pending_numbers = [], []
            else:
                pending_numbers = number_cells
    return groups


def _cells_amount(cells: list[Cell], layout: Layout) -> tuple[float | None, float | None, float | None, str]:
    threshold = _amount_threshold(layout)
    numbers = [c for c in cells if is_number_cell(c.text)]
    price_numbers = [c for c in numbers if c.x2 >= threshold] or numbers
    if not price_numbers:
        return None, None, None, ""
    amount_cell = max(price_numbers, key=lambda c: c.x2)
    amount = parse_number(amount_cell.text)

    qty = None
    qty_categories = {"menu.cnt", "menu.sub.cnt"}
    for cell in numbers:
        if cell.category in qty_categories:
            qty = parse_number(cell.text)
            break
    if qty is None:
        candidates = []
        for cell in numbers:
            if cell is amount_cell or cell.x2 >= amount_cell.x1:
                continue
            value = parse_number(cell.text)
            if value is not None and 1 <= value <= 99 and float(value).is_integer():
                candidates.append(value)
        qty = min(candidates) if candidates else None

    unit_price = None
    for cell in numbers:
        if cell.category == "menu.unitprice" or cell.text.strip().startswith("@"):
            unit_price = parse_number(cell.text)
            break

    name_parts = [c.text for c in sorted(cells, key=lambda c: c.x1) if not is_number_cell(c.text)]
    # Drop single-letter OCR noise ("W ICE ...") only when a longer token exists.
    if len(name_parts) > 1:
        name_parts = [p for p in name_parts if not (len(p.strip()) == 1 and p.strip().isalpha())]
    name = " ".join(part for part in name_parts if part.strip()).strip()
    # OCR sometimes merges the qty into the name: "1 EGG TART", "1x EGG TART".
    if qty is None:
        for pattern in (
            r"^(\d{1,2})\s*[xX]\s+(.+)$",
            r"^[xX]\s*(\d{1,2})\s+(.+)$",
            r"^(\d{1,2})\s+(.+)$",
        ):
            match = re.match(pattern, name)
            if match:
                qty = float(match.group(1))
                name = match.group(2).strip()
                break
    if qty is None:
        match = re.match(r"^(.+?)\s+(\d{1,2})\s*[xX]$", name)
        if match:
            name = match.group(1).strip()
            qty = float(match.group(2))
    return amount, qty, unit_price, name


def repair_receipt(pred: dict[str, Any]) -> dict[str, Any]:
    """Arithmetic repairs for common OCR extra/missing-zero errors."""
    result = dict(pred)
    payment = dict(result.get("payment") or {"cash": None, "change": None, "card": None})
    subtotal = parse_number(result.get("subtotal"))
    total = parse_number(result.get("total"))
    tax = parse_number(result.get("tax"))
    cash = parse_number(payment.get("cash"))
    change = parse_number(payment.get("change"))
    card = parse_number(payment.get("card"))
    discount = parse_number(result.get("_discount"))

    # subtotal = total + discount is more reliable than a noisy OCR subtotal.
    if total and discount and discount > 0:
        expected_subtotal = total + discount
        if subtotal is None or not close_number(subtotal, expected_subtotal, rel=0.02):
            subtotal = expected_subtotal

    if subtotal and total and close_number(total / 10, subtotal, rel=0.001):
        total = total / 10
    if total and cash and close_number(cash / 10, total, rel=0.001):
        cash = cash / 10
    if total and card and close_number(card / 10, total, rel=0.001):
        card = card / 10
    if total and cash and cash > total and (change is None or not close_number(cash - total, change)):
        change = cash - total
    if total and cash and cash >= total and change is not None and change < 0:
        change = cash - total
    if subtotal and change is not None:
        expected_cash = subtotal + change
        if cash is None:
            cash = expected_cash
        elif cash < subtotal and close_number(cash * 10, expected_cash, rel=0.001):
            cash = expected_cash

    # If total is essentially subtotal, OCR likely added an extra zero.
    if subtotal and total and close_number(total, subtotal, rel=0.01):
        total = subtotal

    items = result.get("items") or []
    item_sum = sum(parse_number(item.get("amount")) or 0.0 for item in items if isinstance(item, dict))

    # OCR can drop a leading digit from one item amount (82,000 -> 2,000).
    # If subtotal is known and exactly one item is an order of magnitude
    # smaller than the others, put the missing difference back into it.
    if subtotal and len(items) >= 2 and item_sum:
        amounts = [parse_number(item.get("amount")) or 0.0 for item in items]
        max_amount = max(amounts)
        smallest_index = min(range(len(amounts)), key=lambda i: amounts[i])
        diff = subtotal - item_sum
        if (
            diff > 0
            and amounts[smallest_index] < 0.15 * max_amount
            and diff > 0.3 * subtotal
        ):
            items[smallest_index]["amount"] = amounts[smallest_index] + diff
            item_sum += diff
        result["items"] = items

    # Reconcile one clearly suspicious item with the subtotal. The item furthest
    # from the median is adjusted only if that choice is unambiguous.
    if subtotal and len(items) >= 2 and item_sum and not close_number(item_sum, subtotal, rel=0.01):
        amounts = [parse_number(item.get("amount")) or 0.0 for item in items]
        median = sorted(amounts)[len(amounts) // 2]
        deviations = sorted(((abs(amount - median), i) for i, amount in enumerate(amounts)), reverse=True)
        diff = subtotal - item_sum
        if len(deviations) == 1 or deviations[0][0] - deviations[1][0] >= 0.2 * max(amounts):
            target = deviations[0][1]
            new_amount = amounts[target] + diff
            if new_amount > 0:
                items[target]["amount"] = new_amount
                item_sum += diff
        result["items"] = items

    if items and total and item_sum:
        # A single item cannot cost more than the receipt total.
        if len(items) == 1 and parse_number(items[0].get("amount")) and parse_number(items[0]["amount"]) > total * 1.05:
            items[0]["amount"] = total
            item_sum = total
        # Extra zero on subtotal/total, e.g. item 11,000 -> total 110,000.
        if close_number(total, item_sum * 10, rel=0.01):
            total = item_sum
            if subtotal is not None:
                subtotal = item_sum
        # total = subtotal + tax; use the item sum to repair OCR noise.
        if total > item_sum and subtotal is not None and close_number(subtotal, item_sum, rel=0.02):
            subtotal = item_sum
            if tax is not None:
                tax = total - item_sum
        result["items"] = items

    if subtotal and total and close_number(total, subtotal, rel=0.01):
        total = subtotal

    result["subtotal"] = subtotal
    result["tax"] = tax
    result["total"] = total
    result["payment"] = {"cash": cash, "change": change, "card": card}
    return result


def confidence(pred: dict[str, Any] | None, layout: Layout) -> float:
    """Deterministic confidence for choosing full-frame vs tiled OCR."""
    if not isinstance(pred, dict):
        return 0.0
    items = [item for item in (pred.get("items") or []) if isinstance(item, dict)]
    total = parse_number(pred.get("total"))
    subtotal = parse_number(pred.get("subtotal"))
    tax = parse_number(pred.get("tax"))
    payment = pred.get("payment") or {}
    payment_values = [parse_number(payment.get(k)) for k in ("cash", "change", "card")]
    item_sum = sum(parse_number(item.get("amount")) or 0.0 for item in items)

    score = 0.0
    if items:
        score += 2.0 + 0.2 * len(items)
    if total is not None:
        score += 2.0
    if subtotal is not None:
        score += 0.5
    if tax is not None:
        score += 0.5
    if any(value is not None for value in payment_values):
        score += 1.0
    if total is not None and item_sum and close_number(total, item_sum, rel=0.02):
        score += 1.0
    if total is not None and subtotal is not None and tax is not None and close_number(
        total, subtotal + tax, rel=0.02
    ):
        score += 1.0
    return score


def select_best(
    candidates: list[tuple[str, dict[str, Any], Layout]],
) -> tuple[str, dict[str, Any], Layout, float]:
    """Pick the highest-confidence candidate; prefer the first on ties."""
    best = None
    best_score = -1.0
    for name, pred, layout in candidates:
        score = confidence(pred, layout)
        if score > best_score + 1e-9:
            best = (name, pred, layout, score)
            best_score = score
    if best is None:
        raise ValueError("No candidates")
    return best


def heuristic_receipt(layout: Layout) -> dict[str, Any]:
    """No-model baseline: rows, keywords, rightmost price, qty only on the left."""
    result: dict[str, Any] = {
        "items": [],
        "subtotal": None,
        "tax": None,
        "total": None,
        "payment": {"cash": None, "change": None, "card": None},
    }

    for row in layout.rows:
        keyword = _row_keyword(row)
        if keyword is None:
            continue
        if keyword == "qty_counter":
            continue
        amount = _row_amount(row, keyword)
        if amount is None:
            continue
        if keyword in {"subtotal", "tax", "total"}:
            result[keyword] = amount
        elif keyword in {"cash", "change", "card"}:
            result["payment"][keyword] = amount
        elif keyword == "discount":
            result["_discount"] = amount

    for group in _item_groups(layout):
        amount, qty, unit_price, name = _cells_amount(group, layout)
        if not name or amount is None:
            continue
        if any(_has_alias(name, role) for role in ALIASES):
            continue
        if "rounding" in norm_text(name):
            continue
        result["items"].append(
            {"name": name, "qty": qty, "unit_price": unit_price, "amount": amount}
        )
    return repair_receipt(result)
