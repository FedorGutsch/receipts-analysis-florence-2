"""Lightweight CORD-style scoring without importing the legacy torch/pandas bundle."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any


def parse_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("\u00a0", " ").replace("Rp", "").replace("rp", "")
    text = re.sub(r"[^\d,.\-]", "", text)
    if not text or text in {"-", ".", ","}:
        return None
    negative = text.startswith("-")
    text = text.lstrip("-")
    if "," in text and "." in text:
        text = (
            text.replace(".", "").replace(",", ".")
            if text.rfind(",") > text.rfind(".")
            else text.replace(",", "")
        )
    elif "," in text:
        fraction = text.rsplit(",", 1)[-1]
        text = text.replace(",", "." if len(fraction) in (1, 2) else "")
    elif text.count(".") > 1:
        text = text.replace(".", "")
    try:
        number = float(text)
    except ValueError:
        return None
    return -number if negative else number


def norm_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def close_number(
    a: float | None, b: float | None, rel: float = 0.01, abs_tol: float = 0.01
) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def _as_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def _get_path(data: Any, path: tuple[str, ...]) -> Any:
    current = data
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def match_items(
    gt_items: list[dict[str, Any]], pred_items: list[dict[str, Any]]
) -> tuple[list[tuple[int, int]], int, int]:
    candidates: list[tuple[float, int, int]] = []
    for i, gt in enumerate(gt_items):
        gname = norm_text(gt.get("name"))
        gamount = parse_number(gt.get("amount"))
        for j, pred in enumerate(pred_items):
            pname = norm_text(pred.get("name"))
            similarity = SequenceMatcher(None, gname, pname).ratio() if gname and pname else 0.0
            amount_ok = gamount is None or (
                parse_number(pred.get("amount")) is not None
                and close_number(gamount, parse_number(pred.get("amount")))
            )
            if similarity >= 0.65 and amount_ok:
                candidates.append((similarity, i, j))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, i, j in candidates:
        if i not in used_gt and j not in used_pred:
            matches.append((i, j))
            used_gt.add(i)
            used_pred.add(j)
    return matches, len(gt_items), len(pred_items)


def score_receipt(truth: dict[str, Any], pred: dict[str, Any] | None) -> dict[str, Any]:
    base = {
        "json_ok": False,
        "schema_ok": False,
        "item_precision": 0.0,
        "item_recall": 0.0,
        "item_f1": 0.0,
        "scalar_acc": 0.0,
        "item_field_acc": 0.0,
        "total_ok": False,
        "payment_ok": False,
        "core_exact": False,
        "null_false_positives": 0,
    }
    if not isinstance(pred, dict):
        return base
    base["json_ok"] = True
    base["schema_ok"] = (
        isinstance(pred.get("items"), (list, dict)) and "total" in pred and "payment" in pred
    )

    gt_items = _as_items(truth.get("items"))
    pred_items = _as_items(pred.get("items"))
    matches, n_gt, n_pred = match_items(gt_items, pred_items)
    precision = len(matches) / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0)
    recall = len(matches) / n_gt if n_gt else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    scalar_paths = [
        ("subtotal",),
        ("tax",),
        ("total",),
        ("payment", "cash"),
        ("payment", "change"),
        ("payment", "card"),
    ]
    scalar_correct = 0
    scalar_total = 0
    null_fp = 0
    for path in scalar_paths:
        gt_value = _get_path(truth, path)
        pred_value = _get_path(pred, path)
        if gt_value is None:
            if pred_value is not None:
                null_fp += 1
            continue
        scalar_total += 1
        if close_number(parse_number(gt_value), parse_number(pred_value)):
            scalar_correct += 1

    field_correct = 0
    field_total = 0
    for gt_index, pred_index in matches:
        gt_item = gt_items[gt_index]
        pred_item = pred_items[pred_index]
        for field in ("name", "qty", "unit_price", "amount"):
            gt_value = gt_item.get(field)
            if gt_value is None:
                continue
            field_total += 1
            if field == "name":
                if norm_text(gt_value) == norm_text(pred_item.get(field)):
                    field_correct += 1
            elif close_number(parse_number(gt_value), parse_number(pred_item.get(field))):
                field_correct += 1

    gt_total = parse_number(truth.get("total"))
    pred_total = parse_number(pred.get("total"))
    total_ok = (gt_total is None and pred_total is None) or close_number(gt_total, pred_total)
    gt_payment_raw = truth.get("payment")
    gt_payment = gt_payment_raw if isinstance(gt_payment_raw, dict) else {}
    pred_payment_raw = pred.get("payment")
    pred_payment = pred_payment_raw if isinstance(pred_payment_raw, dict) else {}
    gt_payment_fields = {key: value for key, value in gt_payment.items() if value is not None}
    if gt_payment_fields:
        payment_ok = all(
            close_number(parse_number(value), parse_number(pred_payment.get(key)))
            for key, value in gt_payment_fields.items()
        )
    else:
        payment_ok = all(value is None for value in pred_payment.values())

    base.update(
        {
            "item_precision": precision,
            "item_recall": recall,
            "item_f1": f1,
            "scalar_acc": scalar_correct / scalar_total if scalar_total else 1.0,
            "item_field_acc": field_correct / field_total if field_total else 1.0,
            "total_ok": total_ok,
            "payment_ok": payment_ok,
            "core_exact": f1 >= 1.0 and scalar_correct == scalar_total and total_ok and payment_ok,
            "null_false_positives": null_fp,
        }
    )
    return base


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    count = len(rows)
    return {
        "n": count,
        "json_valid_rate": sum(1 for row in rows if row["json_ok"]) / count,
        "schema_rate": sum(1 for row in rows if row["schema_ok"]) / count,
        "item_f1": sum(row["item_f1"] for row in rows) / count,
        "item_field_acc": sum(row["item_field_acc"] for row in rows) / count,
        "scalar_acc": sum(row["scalar_acc"] for row in rows) / count,
        "core_exact_count": sum(1 for row in rows if row["core_exact"]),
        "core_exact_rate": sum(1 for row in rows if row["core_exact"]) / count,
        "total_acc": sum(1 for row in rows if row["total_ok"]) / count,
        "payment_acc": sum(1 for row in rows if row["payment_ok"]) / count,
    }
