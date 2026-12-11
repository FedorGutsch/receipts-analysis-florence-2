"""Visual debugging for receipt OCR/layout/VLM experiments.

The goal is to make three things obvious:

1. what the model actually sees (resize, tiling, SmolVLM patches);
2. what OCR/GT boxes were found and how they were grouped into rows/columns;
3. which fields the model got right or wrong.

All functions return PIL images or HTML artifacts; no model inference is done
here except the SmolVLM image processor used to reconstruct its patch grid.
"""

from __future__ import annotations

import base64
import html
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from cord_bench import canonicalize_prediction, close_number, match_items, norm_text, parse_number

ROOT = Path(__file__).resolve().parent
IMAGES_DIR = ROOT / "cord" / "test" / "images"
RESULTS_DIR = ROOT / "results"

# Roles are stable across CORD categories and future Florence OCR output.
COLORS: dict[str, tuple[int, int, int]] = {
    "name": (52, 152, 219),
    "qty": (46, 204, 113),
    "unit_price": (243, 156, 18),
    "amount": (231, 76, 60),
    "subtotal": (155, 89, 182),
    "tax": (142, 68, 173),
    "total": (192, 57, 43),
    "payment": (26, 188, 156),
    "code": (149, 165, 166),
    "other": (127, 140, 141),
    "header": (189, 195, 199),
    "match": (46, 204, 113),
    "mismatch": (231, 76, 60),
    "unknown": (149, 165, 166),
}

LEGEND_ROLES = [
    ("name", "name"),
    ("qty", "qty"),
    ("unit_price", "unit price"),
    ("amount", "amount"),
    ("subtotal", "subtotal/tax"),
    ("total", "total"),
    ("payment", "payment"),
    ("other", "other"),
]

CATEGORY_ROLE: dict[str, str] = {
    "menu.nm": "name",
    "menu.cnt": "qty",
    "menu.num": "code",
    "menu.unitprice": "unit_price",
    "menu.price": "amount",
    "menu.itemsubtotal": "amount",
    "menu.sub.nm": "name",
    "menu.sub.cnt": "qty",
    "menu.sub.price": "amount",
    "sub_total.subtotal_price": "subtotal",
    "sub_total.tax_price": "tax",
    "sub_total.discount_price": "subtotal",
    "sub_total.etc": "subtotal",
    "total.total_price": "total",
    "total.cashprice": "payment",
    "total.changeprice": "payment",
    "total.creditcardprice": "payment",
    "total.menuqty_cnt": "qty",
}

KEYWORDS: dict[str, list[str]] = {
    "subtotal": ["subtotal", "sub total", "sub-total", "dpp"],
    "tax": ["tax", "ppn", "vat", "pajak"],
    "total": ["total", "jumlah", "grand total", "total bayar"],
    "cash": ["cash", "tunai", "bayar", "cashier"],
    "change": ["change", "kembali", "kembalian"],
    "card": ["card", "credit", "debit", "kredit", "kartu"],
    "discount": ["disc", "discount", "potongan"],
}

NUM_RE = re.compile(r"^\d[\d.,]*$")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Box:
    text: str
    bbox: tuple[float, float, float, float]
    role: str = "other"
    category: str | None = None
    row_id: int | None = None
    quad: list[tuple[float, float]] | None = None
    source: str = "ocr"
    status: bool | None = None

    @property
    def center_x(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def center_y(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


@dataclass
class Row:
    boxes: list[Box] = field(default_factory=list)
    row_id: int | None = None

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        if not self.boxes:
            return (0, 0, 0, 0)
        return (
            min(b.bbox[0] for b in self.boxes),
            min(b.bbox[1] for b in self.boxes),
            max(b.bbox[2] for b in self.boxes),
            max(b.bbox[3] for b in self.boxes),
        )

    @property
    def center_y(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def text(self) -> str:
        return " ".join(b.text for b in sorted(self.boxes, key=lambda b: b.bbox[0]))


@dataclass
class Column:
    x_center: float
    x1: float
    x2: float
    role: str = "number"
    count: int = 0
    median_value: float | None = None


# ---------------------------------------------------------------------------
# Geometry and CORD loading
# ---------------------------------------------------------------------------


def _quad_bbox(quad: dict[str, float]) -> tuple[float, float, float, float]:
    xs = [quad["x1"], quad["x2"], quad["x3"], quad["x4"]]
    ys = [quad["y1"], quad["y2"], quad["y3"], quad["y4"]]
    return (min(xs), min(ys), max(xs), max(ys))


def _quad_points(quad: dict[str, float]) -> list[tuple[float, float]]:
    return [
        (quad["x1"], quad["y1"]),
        (quad["x2"], quad["y2"]),
        (quad["x3"], quad["y3"]),
        (quad["x4"], quad["y4"]),
    ]


def category_to_role(category: str | None) -> str:
    if not category:
        return "other"
    if category in CATEGORY_ROLE:
        return CATEGORY_ROLE[category]
    if category.startswith("menu.sub."):
        return "name"
    if category.startswith("menu."):
        return "amount"
    if category.startswith("sub_total."):
        return "subtotal"
    if category.startswith("total."):
        return "total"
    return "other"


def cord_boxes(record: dict[str, Any], group_words: bool = True) -> list[Box]:
    """Build line-level boxes from CORD `valid_line` annotations."""
    raw = json.loads(record["raw_ground_truth"])
    boxes: list[Box] = []
    for line in raw.get("valid_line", []):
        words = line.get("words", [])
        if not words:
            continue
        category = line.get("category")
        # CORD stores row_id on words; older exports sometimes put it on the line.
        row_id = line.get("row_id") or words[0].get("row_id")
        if group_words:
            xs: list[float] = []
            ys: list[float] = []
            for word in words:
                bbox = _quad_bbox(word["quad"])
                xs.extend([bbox[0], bbox[2]])
                ys.extend([bbox[1], bbox[3]])
            text = " ".join(w.get("text", "") for w in words)
            boxes.append(
                Box(
                    text=text,
                    bbox=(min(xs), min(ys), max(xs), max(ys)),
                    role=category_to_role(category),
                    category=category,
                    row_id=row_id,
                    source="cord_gt",
                )
            )
        else:
            for word in words:
                boxes.append(
                    Box(
                        text=word.get("text", ""),
                        bbox=_quad_bbox(word["quad"]),
                        role=category_to_role(category),
                        category=category,
                        row_id=row_id,
                        quad=_quad_points(word["quad"]),
                        source="cord_gt",
                    )
                )
    return boxes


def boxes_to_rows(boxes: Iterable[Box], tol_ratio: float = 0.6) -> list[Row]:
    """Group boxes into text rows. CORD row_id wins when available."""
    boxes = list(boxes)
    if not boxes:
        return []

    if all(b.row_id is not None for b in boxes):
        groups: dict[int, list[Box]] = {}
        for box in boxes:
            groups.setdefault(int(box.row_id), []).append(box)
        rows = [Row(boxes=sorted(group, key=lambda b: b.bbox[0]), row_id=row_id) for row_id, group in groups.items()]
        return sorted(rows, key=lambda r: r.center_y)

    heights = sorted(max(1.0, b.height) for b in boxes)
    median_height = heights[len(heights) // 2]
    center_tol = max(8.0, tol_ratio * median_height)

    rows: list[Row] = []
    for box in sorted(boxes, key=lambda b: (b.center_y, b.center_x)):
        best: Row | None = None
        best_distance = float("inf")
        for row in rows:
            distance = abs(box.center_y - row.center_y)
            if distance <= center_tol:
                if distance < best_distance:
                    best, best_distance = row, distance
        if best is None:
            rows.append(Row(boxes=[box]))
        else:
            best.boxes.append(box)
    return sorted(rows, key=lambda r: r.center_y)


def _is_number(text: str) -> bool:
    cleaned = re.sub(r"[^\d.,]", "", text or "")
    return bool(cleaned) and any(ch.isdigit() for ch in cleaned)


def detect_columns(rows: Iterable[Row], image_width: float) -> list[Column]:
    """Cluster right-aligned numeric boxes into approximate receipt columns."""
    numeric = [b for row in rows for b in row.boxes if _is_number(b.text)]
    if not numeric:
        return []
    right_edges = sorted({round(b.bbox[2], 1) for b in numeric})
    clusters: list[list[float]] = []
    gap = max(12.0, image_width * 0.02)
    for x in right_edges:
        if not clusters or x - clusters[-1][-1] > gap:
            clusters.append([x])
        else:
            clusters[-1].append(x)

    def cluster_role(members: list[Box], fallback: str) -> str:
        categories = [b.category for b in members if b.category]
        if any(c in {"menu.price", "menu.itemsubtotal"} for c in categories):
            return "amount"
        if "menu.unitprice" in categories:
            return "unit_price"
        if any(c in {"menu.cnt", "total.menuqty_cnt"} for c in categories):
            return "qty"
        if any(c and (c.startswith("total.") or c.startswith("sub_total.")) for c in categories):
            return "total"
        if "menu.num" in categories:
            return "code"
        return fallback

    values = []
    for cluster in clusters:
        center = sum(cluster) / len(cluster)
        members = [b for b in numeric if min(cluster) - gap <= b.bbox[2] <= max(cluster) + gap]
        parsed = [parse_number(b.text) for b in members]
        parsed = [v for v in parsed if v is not None]
        role = cluster_role(members, "number")
        values.append(
            Column(
                x_center=center,
                x1=min(b.bbox[0] for b in members) if members else center,
                x2=max(b.bbox[2] for b in members) if members else center,
                role=role,
                count=len(members),
                median_value=sorted(parsed)[len(parsed) // 2] if parsed else None,
            )
        )

    values.sort(key=lambda c: c.x_center)
    if values and values[-1].role == "number":
        values[-1].role = "amount"
    if len(values) >= 2 and values[-2].role == "number":
        values[-2].role = "unit_price"
    for column in values:
        if column.role != "number":
            continue
        if column.median_value is not None and abs(column.median_value) <= 100 and float(column.median_value).is_integer():
            column.role = "qty"
        else:
            column.role = "code"
    return values


def _fuzzy_match(text: str, variants: list[str], threshold: float = 0.8) -> bool:
    from difflib import SequenceMatcher

    normalized = norm_text(text)
    if not normalized:
        return False
    for variant in variants:
        candidate = norm_text(variant)
        if candidate in normalized or normalized in candidate:
            return True
        if SequenceMatcher(None, normalized, candidate).ratio() >= threshold:
            return True
    return False


def table_bbox(rows: Iterable[Row], boxes: Iterable[Box] | None = None) -> tuple[float, float, float, float] | None:
    """Find the item table region: item rows above the first total/payment anchor."""
    rows = list(rows)
    if not rows:
        return None

    explicit = [b for b in (boxes or []) if b.category and b.category.startswith("menu.")]
    if explicit:
        return (
            min(b.bbox[0] for b in explicit),
            min(b.bbox[1] for b in explicit),
            max(b.bbox[2] for b in explicit),
            max(b.bbox[3] for b in explicit),
        )

    anchor_index = None
    for idx, row in enumerate(rows):
        if any(
            _fuzzy_match(row.text, KEYWORDS[key])
            for key in ("subtotal", "tax", "total", "cash", "change", "card")
        ):
            anchor_index = idx
            break

    candidates = rows[:anchor_index] if anchor_index is not None else rows
    item_rows = [row for row in candidates if any(_is_number(b.text) for b in row.boxes)]
    if not item_rows:
        item_rows = candidates
    if not item_rows:
        return None
    return (
        min(row.bbox[0] for row in item_rows),
        min(row.bbox[1] for row in item_rows),
        max(row.bbox[2] for row in item_rows),
        max(row.bbox[3] for row in item_rows),
    )


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def _font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def fit_image(image: Image.Image, max_width: int = 1200, max_height: int = 1600) -> tuple[Image.Image, float]:
    scale = min(1.0, max_width / image.width, max_height / image.height)
    if scale >= 1.0:
        return image.copy(), 1.0
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.LANCZOS), scale


def _label(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, fill: tuple[int, int, int], font: ImageFont.ImageFont) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 2
    draw.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], fill=(255, 255, 255))
    draw.text((x, y), text, fill=fill, font=font)


def _with_legend(image: Image.Image, entries: list[tuple[str, str]], title: str | None = None) -> Image.Image:
    """Put the legend in a white strip above the image instead of covering it."""
    font = _font(14)
    columns = 2 if len(entries) > 4 else 1
    per_column = math.ceil(len(entries) / columns)
    line_height = 20
    col_width = 190
    header_h = 12 + (22 if title else 0) + per_column * line_height
    canvas = Image.new("RGB", (max(image.width, columns * col_width + 16), image.height + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    cursor_y = 8
    if title:
        draw.text((8, cursor_y), title, fill=(30, 30, 30), font=_font(14))
        cursor_y += 22
    for index, (role, label) in enumerate(entries):
        col = index // per_column
        row = index % per_column
        x = 8 + col * col_width
        y = cursor_y + row * line_height
        color = COLORS.get(role, COLORS["other"])
        draw.rectangle([x, y + 3, x + 18, y + 13], fill=color)
        draw.text((x + 24, y), label, fill=(30, 30, 30), font=font)
    canvas.paste(image, (0, header_h))
    return canvas


def draw_boxes(
    image: Image.Image,
    boxes: Iterable[Box],
    title: str | None = None,
    show_ids: bool = True,
    status_mode: bool = False,
    max_width: int = 1200,
    max_height: int = 1600,
) -> Image.Image:
    """Draw GT/OCR boxes, optionally colored by correctness (`status_mode`)."""
    boxes = list(boxes)
    display, scale = fit_image(image.convert("RGB"), max_width=max_width, max_height=max_height)
    draw = ImageDraw.Draw(display)
    font = _font(13)
    for index, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = [v * scale for v in box.bbox]
        if status_mode and box.status is not None:
            color = COLORS["match"] if box.status else COLORS["mismatch"]
        else:
            color = COLORS.get(box.role, COLORS["other"])
        if box.quad:
            points = [(px * scale, py * scale) for px, py in box.quad]
            draw.polygon(points, outline=color, width=2)
        else:
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        if show_ids:
            label = f"{index}"
            if status_mode and box.status is not None:
                label += " OK" if box.status else " X"
            _label(draw, (x1 + 2, max(0, y1 - 16)), label, color, font)
    if status_mode:
        entries = [("match", "correct"), ("mismatch", "wrong / missing"), ("unknown", "not scored")]
    else:
        entries = [(role, label) for role, label in LEGEND_ROLES]
    return _with_legend(display, entries, title=title)


def draw_rows_columns(
    image: Image.Image,
    rows: Iterable[Row],
    columns: Iterable[Column],
    table: tuple[float, float, float, float] | None = None,
    title: str | None = None,
    max_width: int = 1200,
    max_height: int = 1600,
) -> Image.Image:
    rows = list(rows)
    columns = list(columns)
    display, scale = fit_image(image.convert("RGB"), max_width=max_width, max_height=max_height)
    overlay = Image.new("RGBA", display.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(13)

    for index, row in enumerate(rows):
        x1, y1, x2, y2 = [v * scale for v in row.bbox]
        fill = (52, 152, 219, 28) if index % 2 == 0 else (155, 89, 182, 22)
        draw.rectangle([x1, y1, x2, y2], fill=fill, outline=(80, 80, 80, 120), width=1)
        _label(draw, (max(2, x1 - 24), max(2, y1)), f"r{row.row_id if row.row_id is not None else index}", (60, 60, 60), font)

    for column in columns:
        x = column.x_center * scale
        dash = 10
        for y in range(0, display.height, dash * 2):
            draw.line([(x, y), (x, min(display.height, y + dash))], fill=(120, 120, 120, 180), width=2)
        _label(draw, (x - 20, 4), column.role, (60, 60, 60), font)

    if table:
        x1, y1, x2, y2 = [v * scale for v in table]
        draw.rectangle([x1, y1, x2, y2], outline=(231, 76, 60, 255), width=4)
        _label(draw, (x1, max(0, y1 - 18)), "table", (231, 76, 60), font)

    display = Image.alpha_composite(display.convert("RGBA"), overlay).convert("RGB")
    return _with_legend(
        display,
        [("name", "row band"), ("amount", "table bbox"), ("other", "column line")],
        title=title,
    )


def draw_tiling_grid(
    image: Image.Image,
    tile_size: int = 768,
    overlap: float = 0.25,
    title: str | None = None,
    max_width: int = 1200,
    max_height: int = 1600,
) -> Image.Image:
    display, scale = fit_image(image.convert("RGB"), max_width=max_width, max_height=max_height)
    draw = ImageDraw.Draw(display)
    font = _font(13)
    stride = max(1, int(tile_size * (1 - overlap)))
    xs = list(range(0, max(1, image.width - tile_size + 1), stride)) or [0]
    ys = list(range(0, max(1, image.height - tile_size + 1), stride)) or [0]
    if xs[-1] + tile_size < image.width:
        xs.append(max(0, image.width - tile_size))
    if ys[-1] + tile_size < image.height:
        ys.append(max(0, image.height - tile_size))
    tile_id = 0
    for y in ys:
        for x in xs:
            x1, y1 = x * scale, y * scale
            x2, y2 = min(display.width, (x + tile_size) * scale), min(display.height, (y + tile_size) * scale)
            draw.rectangle([x1, y1, x2, y2], outline=(231, 76, 60), width=2)
            _label(draw, (x1 + 2, y1 + 2), f"t{tile_id}", (231, 76, 60), font)
            tile_id += 1
    return _with_legend(display, [("amount", f"{tile_id} tiles @ {tile_size}px")], title=title)


# ---------------------------------------------------------------------------
# SmolVLM input view
# ---------------------------------------------------------------------------


def smolvlm_patch_grid(
    image: Image.Image,
    processor: Any,
    title: str | None = None,
    thumb: int = 170,
    cols: int | None = None,
) -> Image.Image:
    """Reconstruct the 512×512 patches SmolVLM actually sees."""
    inputs = processor.image_processor(images=[image], return_tensors="pt")
    pixel_values = inputs["pixel_values"][0]
    masks = inputs.get("pixel_attention_mask")
    n = pixel_values.shape[0]
    cols = cols or min(6, n)
    rows = math.ceil(n / cols)
    gap = 8
    header = 44
    width = cols * thumb + (cols + 1) * gap
    height = header + rows * (thumb + 22) + (rows + 1) * gap
    canvas = Image.new("RGB", (max(320, width), height), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    font = _font(13)

    draw.text(
        (gap, 10),
        f"SmolVLM input: {n} patches × 64 visual tokens = {n * 64} tokens",
        fill=(30, 30, 30),
        font=_font(15),
    )
    for idx in range(n):
        patch = (pixel_values[idx] * 0.5 + 0.5).clamp(0, 1)
        patch = (patch.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
        patch_img = Image.fromarray(patch)
        if masks is not None and int(masks[0, idx].sum()) < masks.shape[-1] * masks.shape[-2] * 0.5:
            patch_img = patch_img.convert("L").convert("RGB")
        patch_img = patch_img.resize((thumb, thumb), Image.LANCZOS)
        r, c = divmod(idx, cols)
        x = gap + c * (thumb + gap)
        y = header + gap + r * (thumb + 22 + gap)
        canvas.paste(patch_img, (x, y))
        draw.rectangle([x, y, x + thumb, y + thumb], outline=(180, 180, 180), width=1)
        draw.text((x + 4, y + thumb + 3), f"#{idx}", fill=(60, 60, 60), font=font)
    return canvas


def resized_view(
    image: Image.Image,
    size: tuple[int, int] = (768, 768),
    title: str | None = None,
) -> Image.Image:
    """What a fixed-size model input sees, with letterboxing."""
    canvas = Image.new("RGB", size, (235, 236, 238))
    copy = image.convert("RGB")
    copy.thumbnail((size[0], size[1]), Image.LANCZOS)
    x = (size[0] - copy.width) // 2
    y = (size[1] - copy.height) // 2
    canvas.paste(copy, (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, size[0] - 1, size[1] - 1], outline=(180, 180, 180), width=2)
    if title:
        _label(draw, (8, 8), title, (30, 30, 30), _font(14))
    return canvas


# ---------------------------------------------------------------------------
# Output correctness overlay
# ---------------------------------------------------------------------------


def _get_path(data: Any, path: tuple[str, ...]) -> Any:
    cur = data
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _scalar_status(truth: dict[str, Any], pred: dict[str, Any], path: tuple[str, ...]) -> bool | None:
    gt_value = _get_path(truth, path)
    if gt_value is None:
        return None
    pred_value = _get_path(pred, path)
    return close_number(parse_number(gt_value), parse_number(pred_value))


def annotate_statuses(record: dict[str, Any], pred: dict[str, Any] | None) -> list[Box]:
    """Attach correct/wrong/unknown status to CORD GT boxes."""
    boxes = cord_boxes(record)
    truth = record["truth"]
    pred = pred if isinstance(pred, dict) else {}

    gt_items = truth.get("items") or []
    pred_items = pred.get("items") if isinstance(pred.get("items"), list) else []
    matches, _, _ = match_items(gt_items, pred_items)
    matched_gt = {i for i, _ in matches}

    row_to_item: dict[int, int] = {}
    for box in boxes:
        if box.category != "menu.nm" or box.row_id is None:
            continue
        from difflib import SequenceMatcher

        best_index, best_score = None, 0.0
        for index, item in enumerate(gt_items):
            score = SequenceMatcher(None, norm_text(box.text), norm_text(item.get("name"))).ratio()
            if score > best_score:
                best_index, best_score = index, score
        if best_index is not None and best_score >= 0.6:
            row_to_item[int(box.row_id)] = best_index

    scalar_status = {
        "total.total_price": _scalar_status(truth, pred, ("total",)),
        "sub_total.subtotal_price": _scalar_status(truth, pred, ("subtotal",)),
        "sub_total.tax_price": _scalar_status(truth, pred, ("tax",)),
        "total.cashprice": _scalar_status(truth, pred, ("payment", "cash")),
        "total.changeprice": _scalar_status(truth, pred, ("payment", "change")),
        "total.creditcardprice": _scalar_status(truth, pred, ("payment", "card")),
    }

    for box in boxes:
        if box.category in scalar_status:
            box.status = scalar_status[box.category]
        elif box.category and box.category.startswith("menu."):
            item_index = row_to_item.get(int(box.row_id)) if box.row_id is not None else None
            box.status = None if item_index is None else item_index in matched_gt
        else:
            box.status = None
    return boxes


def draw_output_status(
    image: Image.Image,
    record: dict[str, Any],
    pred: dict[str, Any] | None,
    title: str | None = None,
    canonicalize: bool = False,
) -> Image.Image:
    if canonicalize:
        pred = canonicalize_prediction(pred)
    boxes = annotate_statuses(record, pred)
    return draw_boxes(image, boxes, title=title, status_mode=True)


# ---------------------------------------------------------------------------
# Latest run loading and HTML report
# ---------------------------------------------------------------------------


def load_latest_runs(
    results_dir: Path = RESULTS_DIR,
    models: Iterable[str] | None = None,
) -> dict[str, dict[str, Any]]:
    models = set(models) if models is not None else None
    latest: dict[str, tuple[float, dict[str, Any]]] = {}
    for path in Path(results_dir).glob("pytorch-*.json"):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        name = run.get("model")
        if not name or (models is not None and name not in models):
            continue
        mtime = path.stat().st_mtime
        if name not in latest or mtime > latest[name][0]:
            latest[name] = (mtime, run)
    return {name: run for name, (_, run) in latest.items()}


def _run_row(run: dict[str, Any], index: int) -> dict[str, Any] | None:
    for row in run.get("rows", []):
        if row.get("index") == index:
            return row
    return None


def _img_tag(path: Path, alt: str) -> str:
    return f'<img src="{html.escape(path.name)}" alt="{html.escape(alt)}">'


def _json_block(value: Any, limit: int = 3000) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    if len(text) > limit:
        text = text[:limit] + "\n... (truncated)"
    return f"<pre>{html.escape(text)}</pre>"


def render_html_report(
    records: list[dict[str, Any]],
    runs: dict[str, dict[str, Any]],
    out_dir: Path,
    title: str = "CORD receipt debugger",
) -> Path:
    """Write a self-contained HTML index plus PNG overlays for each receipt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for name, run in runs.items():
        agg = run.get("aggregate", {})
        summary_rows.append(
            {
                "model": name,
                "json": agg.get("json_valid_rate"),
                "item_f1": agg.get("item_f1"),
                "lenient_f1": agg.get("lenient_item_f1"),
                "core": agg.get("core_exact_rate"),
                "latency": agg.get("latency_median_s"),
                "memory": agg.get("peak_mem_gb"),
            }
        )
    summary_html = pd.DataFrame(summary_rows).to_html(index=False, float_format=lambda v: f"{v:.3f}")

    sections = []
    for record in records:
        index = record["index"]
        image = Image.open(record["image_file"]).convert("RGB")
        prefix = f"{index:04d}"
        gt_boxes = cord_boxes(record)
        rows = boxes_to_rows(gt_boxes)
        columns = detect_columns(rows, image.width)
        table = table_bbox(rows, gt_boxes)

        gt_path = out_dir / f"{prefix}_gt.png"
        layout_path = out_dir / f"{prefix}_layout.png"
        draw_boxes(image, gt_boxes, title=f"GT OCR boxes — {index:02d}").save(gt_path)
        draw_rows_columns(image, rows, columns, table, title=f"GT layout — {index:02d}").save(layout_path)

        run_sections = []
        for name, run in runs.items():
            row = _run_row(run, index)
            if row is None:
                continue
            pred = row.get("pred")
            pred_for_status = row.get("pred_canonicalized") or pred
            out_path = out_dir / f"{prefix}_{name.replace('/', '_')}_output.png"
            draw_output_status(
                image, record, pred_for_status, title=f"{name} — correctness (canonicalized)"
            ).save(out_path)
            metrics = (
                f"json={row.get('json_ok')} item_f1={row.get('item_f1', 0):.2f} "
                f"core={row.get('core_exact')} latency={row.get('latency_s', 0):.2f}s"
            )
            run_sections.append(
                f"""
                <div class="run">
                  <h4>{html.escape(name)}</h4>
                  <p class="metrics">{html.escape(metrics)}</p>
                  {_img_tag(out_path, f'{name} output status')}
                  <details><summary>predicted JSON</summary>{_json_block(pred)}</details>
                  <details><summary>raw output</summary>{_json_block(row.get('raw', ''))}</details>
                </div>
                """
            )

        sections.append(
            f"""
            <details class="receipt" open>
              <summary><b>index {index:02d}</b> — {html.escape(Path(record['image_file']).name)}</summary>
              <div class="grid">
                <div><h4>ground truth boxes</h4>{_img_tag(gt_path, 'GT boxes')}</div>
                <div><h4>rows / columns / table</h4>{_img_tag(layout_path, 'GT layout')}</div>
              </div>
              {''.join(run_sections)}
              <details><summary>normalized truth</summary>{_json_block(record['truth'])}</details>
            </details>
            """
        )

    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; background: #f6f7f9; color: #222; }}
  h1 {{ margin-bottom: 4px; }}
  .hint {{ color: #666; margin-top: 0; }}
  .summary, .receipt {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin: 16px 0; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  .run {{ margin-top: 16px; border-top: 1px solid #eee; padding-top: 12px; }}
  img {{ max-width: 100%; border: 1px solid #eee; background: #fff; }}
  pre {{ background: #f4f4f4; padding: 8px; overflow: auto; max-height: 360px; font-size: 12px; }}
  table {{ border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #ddd; padding: 4px 8px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  .metrics {{ color: #555; font-family: ui-monospace, monospace; }}
  summary {{ cursor: pointer; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<p class="hint">Green = correct field, red = wrong/missing, gray = not scored. GT boxes are CORD annotations; they are not full OCR coverage.</p>
<div class="summary"><h2>runs</h2>{summary_html}</div>
{''.join(sections)}
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(html_text, encoding="utf-8")
    return index_path
