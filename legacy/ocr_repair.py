"""Selective block re-OCR for failed receipt rows.

Instead of re-running OCR on the whole receipt, crop the item block and the
totals block, pad them to a square, and let Florence see each block at a much
larger effective scale. Then merge item predictions with totals predictions and
apply the arithmetic repairs from layout_json.

This is a deterministic fallback for cases like image 4 where full-frame OCR
drops leading digits in item prices.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from PIL import Image

import florence_ocr as fo
import layout_json as lj
from receipt_viz import Box, Row

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "results" / "ocr_repair"


@dataclass
class Block:
    name: str
    bbox: tuple[int, int, int, int]
    image_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _union_bbox(rows: list[Row]) -> tuple[int, int, int, int] | None:
    if not rows:
        return None
    return (
        int(min(row.bbox[0] for row in rows)),
        int(min(row.bbox[1] for row in rows)),
        int(max(row.bbox[2] for row in rows)),
        int(max(row.bbox[3] for row in rows)),
    )


def make_blocks(layout: lj.Layout, pad: float = 0.04) -> list[Block]:
    """Split a receipt layout into item and totals blocks."""
    rows = layout.rows
    keyword_index = None
    for index, row in enumerate(rows):
        if lj._row_keyword(row) is not None:
            keyword_index = index
            break

    item_rows = [row for row in rows[:keyword_index] if row.cells] if keyword_index is not None else list(rows)
    totals_rows = rows[keyword_index:] if keyword_index is not None else []

    blocks: list[Block] = []
    for name, selected in (("items", item_rows), ("totals", totals_rows)):
        bbox = _union_bbox(selected)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        px = int((x2 - x1) * pad)
        py = int((y2 - y1) * pad)
        blocks.append(Block(name=name, bbox=(max(0, x1 - px), max(0, y1 - py), min(layout.width, x2 + px), min(layout.height, y2 + py))))
    return blocks


def make_block_images(
    image: Image.Image,
    blocks: list[Block],
    index: int,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    size: int = 768,
) -> list[Block]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for block in blocks:
        crop = image.crop(block.bbox)
        scale = min((size * 0.92) / max(1, crop.width), (size * 0.92) / max(1, crop.height))
        resized = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.LANCZOS)
        canvas = Image.new("RGB", (size, size), (255, 255, 255))
        canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
        path = output_dir / f"{index:04d}_{block.name}.png"
        canvas.save(path)
        block.image_path = str(path)
    return blocks


def run_block_ocr(blocks: list[Block], output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    usable = [block for block in blocks if block.image_path]
    records = [{"index": index, "image_file": block.image_path} for index, block in enumerate(usable)]
    result = fo.run_batch(
        records,
        tasks=("<OCR_WITH_REGION>",),
        tile_size=0,
        max_new_tokens=384,
        num_beams=1,
        output_dir=output_dir,
        timeout=1200,
    )
    by_name = {}
    for image in result["images"]:
        block = usable[image["index"]]
        run = image["runs"][0]
        layout = lj.from_florence_boxes(run["boxes"], image["width"], image["height"])
        by_name[block.name] = {
            "block": block.as_dict(),
            "boxes": run["boxes"],
            "layout": layout,
            "pred": lj.heuristic_receipt(layout),
            "latency_s": run["total_s"],
        }
    return by_name


def merge_blocks(block_results: dict[str, Any]) -> dict[str, Any]:
    item = block_results.get("items", {}).get("pred") or {}
    totals = block_results.get("totals", {}).get("pred") or {}
    merged = {
        "items": item.get("items") or [],
        "subtotal": totals.get("subtotal"),
        "tax": totals.get("tax"),
        "total": totals.get("total"),
        "payment": totals.get("payment") or {"cash": None, "change": None, "card": None},
        "_discount": totals.get("_discount"),
    }
    return lj.repair_receipt(merged)


def repair_receipt_image(
    record: dict[str, Any],
    image: Image.Image,
    index: int | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Full block-re-OCR flow for one receipt image."""
    index = record.get("index", 0) if index is None else index
    full = fo.run_batch(
        [dict(record, image_file=str(record["image_file"]))],
        tasks=("<OCR_WITH_REGION>",),
        tile_size=0,
        max_new_tokens=384,
        num_beams=1,
        output_dir=output_dir,
        timeout=1200,
    )
    full_image = full["images"][0]
    full_run = full_image["runs"][0]
    full_layout = lj.from_florence_boxes(full_run["boxes"], full_image["width"], full_image["height"])
    full_pred = lj.heuristic_receipt(full_layout)

    blocks = make_blocks(full_layout)
    blocks = make_block_images(image, blocks, index=index, output_dir=output_dir)
    block_results = run_block_ocr(blocks, output_dir=output_dir)
    merged = merge_blocks(block_results)

    return {
        "index": index,
        "blocks": [block.as_dict() for block in blocks],
        "full_pred": full_pred,
        "block_results": {name: {"pred": value["pred"], "latency_s": value["latency_s"], "boxes": value["boxes"]} for name, value in block_results.items()},
        "merged": merged,
    }
