"""End-to-end receipt processing pipeline.

CLI:
    .venv/bin/python process_receipt.py --image cord/test/images/0004.jpg \
        --output-dir results/pipeline/0004

Pipeline:
    optional classical crop
      -> Florence OCR (full-frame; tiled fallback)
      -> price-aware layout/heuristic JSON
      -> targeted item/totals block re-OCR
      -> arithmetic reconciliation
      -> JSON + debug images

CPU-only. Florence runs in the isolated `.venv_florence` subprocess through
`florence_ocr.run_batch`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

import florence_ocr as fo
import layout_json as lj
import ocr_repair as orp
import receipt_crop as rc
import receipt_viz as viz

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "results" / "pipeline"


@dataclass
class Candidate:
    name: str
    pred: dict[str, Any]
    layout: lj.Layout
    boxes: list[dict[str, Any]]
    latency_s: float
    confidence: float
    image_path: str


@dataclass
class PipelineResult:
    index: int
    input_image: str
    working_image: str
    crop: dict[str, Any] | None
    candidates: list[Candidate] = field(default_factory=list)
    selected: str | None = None
    output: dict[str, Any] | None = None
    timings: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "input_image": self.input_image,
            "working_image": self.working_image,
            "crop": self.crop,
            "selected": self.selected,
            "output": self.output,
            "timings": self.timings,
            "artifacts": self.artifacts,
            "candidates": [
                {
                    "name": candidate.name,
                    "confidence": candidate.confidence,
                    "latency_s": candidate.latency_s,
                    "pred": candidate.pred,
                }
                for candidate in self.candidates
            ],
        }


def _save_working_image(image: Image.Image, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "working.png"
    image.save(path)
    return path


def _run_ocr(image_path: Path, output_dir: Path, tile_size: int, max_new_tokens: int) -> dict[str, Any]:
    record = {"index": 0, "image_file": str(image_path)}
    return fo.run_batch(
        [record],
        tasks=("<OCR_WITH_REGION>",),
        tile_size=tile_size,
        overlap=0.2,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        output_dir=output_dir,
        timeout=1800,
    )


def _candidate_from_run(
    name: str,
    run: dict[str, Any],
    width: int,
    height: int,
    image_path: Path,
) -> Candidate:
    layout = lj.from_florence_boxes(run["boxes"], width, height)
    pred = lj.heuristic_receipt(layout)
    return Candidate(
        name=name,
        pred=pred,
        layout=layout,
        boxes=run["boxes"],
        latency_s=run["total_s"],
        confidence=lj.confidence(pred, layout),
        image_path=str(image_path),
    )


def _crop_if_useful(
    image: Image.Image, mode: str
) -> tuple[Image.Image, dict[str, Any] | None, Image.Image | None]:
    if mode == "off":
        return image, None, None
    result, _ = rc.detect_receipt_cv(image)
    if result is None:
        return image, None, None
    if mode == "auto":
        if result.rect_area_ratio > 0.95 or result.rect_area_ratio < 0.12 or result.score < 0.5:
            return image, result.as_dict(), rc.draw_detection(image, result)
    cropped = rc.crop_receipt(image, result, padding=0.02)
    return cropped, result.as_dict(), rc.draw_detection(image, result)


def _save_boxes(image: Image.Image, boxes: list[dict[str, Any]], path: Path, title: str) -> None:
    def to_viz(box: dict[str, Any]) -> viz.Box:
        quad = None
        if box.get("quad"):
            q = box["quad"]
            quad = list(zip(q[0::2], q[1::2]))
        text = str(box.get("text", ""))
        role = "amount" if any(ch.isdigit() for ch in text) else "name"
        return viz.Box(text=text, bbox=tuple(box["bbox"]), role=role, quad=quad, source="florence")

    viz.draw_boxes(image, [to_viz(box) for box in boxes], title=title).save(path)


def _clean_output(pred: dict[str, Any]) -> dict[str, Any]:
    return {
        "items": pred.get("items") or [],
        "subtotal": pred.get("subtotal"),
        "tax": pred.get("tax"),
        "total": pred.get("total"),
        "payment": pred.get("payment") or {"cash": None, "change": None, "card": None},
    }


def process_image(
    image_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    crop_mode: str = "off",
    tiled_mode: str = "auto",
    block_repair: str = "off",
    max_new_tokens: int = 384,
) -> PipelineResult:
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    started = time.perf_counter()

    original = Image.open(image_path).convert("RGB")
    crop_started = time.perf_counter()
    working, crop_info, crop_overlay = _crop_if_useful(original, crop_mode)
    timings["crop_s"] = time.perf_counter() - crop_started
    if crop_overlay is not None:
        crop_overlay.save(output_dir / "detection.png")
    working_path = _save_working_image(working, output_dir)

    result = PipelineResult(
        index=int(image_path.stem) if image_path.stem.isdigit() else 0,
        input_image=str(image_path),
        working_image=str(working_path),
        crop=crop_info,
        timings=timings,
        artifacts={"working": str(working_path)},
    )
    if crop_overlay is not None:
        result.artifacts["detection"] = str(output_dir / "detection.png")

    ocr_started = time.perf_counter()
    full = _run_ocr(working_path, output_dir / "full", tile_size=0, max_new_tokens=max_new_tokens)
    full_image = full["images"][0]
    full_candidate = _candidate_from_run(
        "full", full_image["runs"][0], full_image["width"], full_image["height"], working_path
    )
    result.candidates.append(full_candidate)
    timings["full_ocr_s"] = time.perf_counter() - ocr_started

    best = full_candidate
    if tiled_mode != "off":
        needs_tiled = len(full_candidate.boxes) < 5 or full_candidate.confidence < 6.0
        if tiled_mode == "always" or needs_tiled:
            tiled_started = time.perf_counter()
            tiled = _run_ocr(working_path, output_dir / "tiled", tile_size=1024, max_new_tokens=max_new_tokens)
            tiled_image = tiled["images"][0]
            tiled_candidate = _candidate_from_run(
                "tiled", tiled_image["runs"][0], tiled_image["width"], tiled_image["height"], working_path
            )
            result.candidates.append(tiled_candidate)
            timings["tiled_ocr_s"] = time.perf_counter() - tiled_started
            if tiled_candidate.confidence > best.confidence:
                best = tiled_candidate

    ocr_best = best
    if block_repair != "off":
        blocks = orp.make_blocks(best.layout)
        if len(blocks) >= 2:
            block_started = time.perf_counter()
            blocks = orp.make_block_images(working, blocks, index=result.index, output_dir=output_dir / "blocks")
            block_results = orp.run_block_ocr(blocks, output_dir=output_dir / "blocks")
            merged = orp.merge_blocks(block_results)
            merged_layout = lj.Layout(width=working.width, height=working.height, rows=[], columns=[], table_bbox=None)
            merged_candidate = Candidate(
                name="block_reocr",
                pred=merged,
                layout=merged_layout,
                boxes=[],
                latency_s=time.perf_counter() - block_started,
                confidence=lj.confidence(merged, merged_layout),
                image_path=str(working_path),
            )
            result.candidates.append(merged_candidate)
            timings["block_reocr_s"] = merged_candidate.latency_s
            choose_block = (
                block_repair == "always"
                and bool(merged.get("items"))
                and merged_candidate.confidence >= best.confidence - 0.25
            ) or merged_candidate.confidence > best.confidence
            if choose_block:
                best = merged_candidate

    result.selected = best.name
    result.output = _clean_output(best.pred)
    result.timings["total_s"] = time.perf_counter() - started

    box_candidate = best if best.boxes else ocr_best
    if box_candidate.boxes:
        boxes_path = output_dir / "ocr_boxes.png"
        _save_boxes(working, box_candidate.boxes, boxes_path, title=f"OCR boxes: {box_candidate.name} (selected: {best.name})")
        result.artifacts["ocr_boxes"] = str(boxes_path)

    (output_dir / "result.json").write_text(
        json.dumps(result.as_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    result.artifacts["result_json"] = str(output_dir / "result.json")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--profile", choices=["cord", "photo", "fast", "manual"], default="cord")
    parser.add_argument("--crop", choices=["auto", "on", "off"], default=None)
    parser.add_argument("--tiled", choices=["auto", "always", "off"], default=None)
    parser.add_argument("--block-repair", choices=["auto", "always", "off"], default=None)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args(argv)

    if args.profile == "cord":
        crop_mode, tiled_mode, block_repair = "off", "always", "off"
    elif args.profile == "photo":
        crop_mode, tiled_mode, block_repair = "auto", "auto", "always"
    elif args.profile == "fast":
        crop_mode, tiled_mode, block_repair = "off", "off", "off"
    else:
        crop_mode, tiled_mode, block_repair = "auto", "auto", "auto"

    crop_mode = args.crop or crop_mode
    tiled_mode = args.tiled or tiled_mode
    block_repair = args.block_repair or block_repair

    image_path = Path(args.image)
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR / image_path.stem
    result = process_image(
        image_path,
        output_dir=output_dir,
        crop_mode=crop_mode,
        tiled_mode=tiled_mode,
        block_repair=block_repair,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
