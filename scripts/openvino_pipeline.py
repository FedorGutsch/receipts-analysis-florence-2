#!/usr/bin/env python
"""OpenVINO Florence-2 OCR + legacy layout/heuristic pipeline.

The OpenVINO IR is produced by scripts/convert_openvino.py and quantized by
scripts/quantize_openvino.py. The box contract is kept identical to
legacy/florence_ocr.py so layout_json does not care which engine produced it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "legacy"))
sys.path.insert(0, str(BASE_DIR / "scripts" / "vendor"))

import florence_ocr as fo  # noqa: E402
import layout_json as lj  # noqa: E402
import ocr_repair as orp  # noqa: E402
import receipt_crop as rc  # noqa: E402
import receipt_viz as viz  # noqa: E402
from ov_florence2_helper import OVFlorence2Model  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor  # noqa: E402


def _clean_output(pred: dict) -> dict:
    return {
        "items": pred.get("items") or [],
        "subtotal": pred.get("subtotal"),
        "tax": pred.get("tax"),
        "total": pred.get("total"),
        "payment": pred.get("payment") or {"cash": None, "change": None, "card": None},
    }


def _offset(boxes: list[fo.FlorenceBox], ox: int, oy: int, tile: int | None) -> None:
    for box in boxes:
        if box.quad:
            box.quad = [
                value + (ox if index % 2 == 0 else oy) for index, value in enumerate(box.quad)
            ]
            box.bbox = fo._quad_to_bbox(box.quad)
        else:
            box.bbox = [box.bbox[0] + ox, box.bbox[1] + oy, box.bbox[2] + ox, box.bbox[3] + oy]
        box.tile = tile


def run_single(
    model,
    processor,
    image: Image.Image,
    task: str,
    max_new_tokens: int,
    num_beams: int,
) -> tuple[list[fo.FlorenceBox], dict]:
    started = time.perf_counter()
    inputs = processor(text=task, images=image, return_tensors="pt")
    preprocess_s = time.perf_counter() - started
    started = time.perf_counter()
    generated = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=num_beams,
    )
    generate_s = time.perf_counter() - started
    text = processor.batch_decode(generated, skip_special_tokens=False)[0]
    boxes = fo._postprocess(processor, text, task, image.size)
    return boxes, {
        "preprocess_s": preprocess_s,
        "generate_s": generate_s,
        "raw_text": text,
    }


def run_tiled(
    model,
    processor,
    image: Image.Image,
    task: str,
    tile_size: int,
    overlap: float,
    max_new_tokens: int,
    num_beams: int,
) -> tuple[list[fo.FlorenceBox], list[dict]]:
    boxes: list[fo.FlorenceBox] = []
    timings = []
    for tile_id, (x1, y1, x2, y2) in enumerate(
        fo._tiles(image.width, image.height, tile_size, overlap)
    ):
        crop = image.crop((x1, y1, x2, y2))
        tile_boxes, timing = run_single(model, processor, crop, task, max_new_tokens, num_beams)
        _offset(tile_boxes, x1, y1, tile_id)
        boxes.extend(tile_boxes)
        timings.append({"tile": tile_id, "bbox": [x1, y1, x2, y2], **timing})
    return fo._dedupe(boxes), timings


def _candidate(name: str, boxes: list[fo.FlorenceBox], width: int, height: int, latency: float):
    layout = lj.from_florence_boxes([box.as_dict() for box in boxes], width, height)
    pred = lj.heuristic_receipt(layout)
    return {
        "name": name,
        "pred": pred,
        "layout": layout,
        "boxes": boxes,
        "latency_s": latency,
        "confidence": lj.confidence(pred, layout),
    }


def _crop_if_useful(image: Image.Image, mode: str):
    if mode == "off":
        return image, None, None
    result, _ = rc.detect_receipt_cv(image)
    if result is None:
        return image, None, None
    if mode == "auto" and (
        result.rect_area_ratio > 0.95 or result.rect_area_ratio < 0.12 or result.score < 0.5
    ):
        return image, result.as_dict(), rc.draw_detection(image, result)
    return (
        rc.crop_receipt(image, result, padding=0.02),
        result.as_dict(),
        rc.draw_detection(image, result),
    )


def _save_boxes(image: Image.Image, boxes: list[fo.FlorenceBox], path: Path, title: str) -> None:
    def to_viz(box: fo.FlorenceBox) -> viz.Box:
        quad = None
        if box.quad:
            quad = list(zip(box.quad[0::2], box.quad[1::2], strict=False))
        role = "amount" if any(char.isdigit() for char in box.text) else "name"
        return viz.Box(text=box.text, bbox=tuple(box.bbox), role=role, quad=quad, source="openvino")

    viz.draw_boxes(image, [to_viz(box) for box in boxes], title=title).save(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--task", default="<OCR_WITH_REGION>")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--tiled", choices=["auto", "always", "off"], default="auto")
    parser.add_argument("--crop", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--block-repair", choices=["auto", "always", "off"], default="off")
    parser.add_argument("--resize-policy", default="adaptive")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(args.image).convert("RGB")
    total_started = time.perf_counter()
    timings: dict[str, float] = {}

    crop_started = time.perf_counter()
    working, crop_info, crop_overlay = _crop_if_useful(image, args.crop)
    timings["crop_s"] = time.perf_counter() - crop_started
    working_path = output_dir / "working.png"
    working.save(working_path)
    artifacts = {"working": str(working_path)}
    if crop_overlay is not None:
        detection_path = output_dir / "detection.png"
        crop_overlay.save(detection_path)
        artifacts["detection"] = str(detection_path)

    print("loading OpenVINO Florence-2")
    load_started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=True
    )
    model = OVFlorence2Model(
        args.model_dir,
        "CPU",
        ov_config={
            "INFERENCE_NUM_THREADS": str(args.threads),
            "PERFORMANCE_HINT": "LATENCY",
        },
    )
    timings["load_s"] = time.perf_counter() - load_started

    candidates = []
    full_started = time.perf_counter()
    full_boxes, full_timing = run_single(
        model, processor, working, args.task, args.max_new_tokens, args.num_beams
    )
    timings["full_s"] = time.perf_counter() - full_started
    full_candidate = _candidate(
        "full", full_boxes, working.width, working.height, timings["full_s"]
    )
    candidates.append(full_candidate)
    best = full_candidate

    needs_tiled = len(full_boxes) < 5 or full_candidate["confidence"] < 6.0
    if args.tiled != "off" and (args.tiled == "always" or needs_tiled):
        tiled_started = time.perf_counter()
        tiled_boxes, tiled_timing = run_tiled(
            model,
            processor,
            working,
            args.task,
            args.tile_size,
            args.overlap,
            args.max_new_tokens,
            args.num_beams,
        )
        timings["tiled_s"] = time.perf_counter() - tiled_started
        tiled_candidate = _candidate(
            "tiled", tiled_boxes, working.width, working.height, timings["tiled_s"]
        )
        candidates.append(tiled_candidate)
        if tiled_candidate["confidence"] > best["confidence"]:
            best = tiled_candidate

    ocr_best = best
    if args.block_repair != "off":
        blocks = orp.make_blocks(best["layout"])
        if len(blocks) >= 2:
            block_started = time.perf_counter()
            blocks = orp.make_block_images(
                working, blocks, index=0, output_dir=output_dir / "blocks"
            )
            block_results = {}
            for block in blocks:
                block_image = Image.open(block.image_path).convert("RGB")
                block_boxes, block_timing = run_single(
                    model, processor, block_image, args.task, args.max_new_tokens, args.num_beams
                )
                block_layout = lj.from_florence_boxes(
                    [box.as_dict() for box in block_boxes], block_image.width, block_image.height
                )
                block_results[block.name] = {
                    "pred": lj.heuristic_receipt(block_layout),
                    "boxes": [box.as_dict() for box in block_boxes],
                    "layout": block_layout,
                    "latency_s": block_timing["generate_s"],
                }
            merged = orp.merge_blocks(block_results)
            merged_layout = lj.Layout(
                width=working.width, height=working.height, rows=[], columns=[], table_bbox=None
            )
            block_candidate = {
                "name": "block_reocr",
                "pred": merged,
                "layout": merged_layout,
                "boxes": [],
                "latency_s": time.perf_counter() - block_started,
                "confidence": lj.confidence(merged, merged_layout),
            }
            candidates.append(block_candidate)
            timings["block_s"] = block_candidate["latency_s"]
            choose_block = (
                args.block_repair == "always"
                and bool(merged.get("items"))
                and block_candidate["confidence"] >= best["confidence"] - 0.25
            ) or block_candidate["confidence"] > best["confidence"]
            if choose_block:
                best = block_candidate

    box_candidate = best if best["boxes"] else ocr_best
    if box_candidate["boxes"]:
        boxes_path = output_dir / "ocr_boxes.png"
        _save_boxes(
            working,
            box_candidate["boxes"],
            boxes_path,
            f"OCR boxes: {box_candidate['name']} (selected: {best['name']})",
        )
        artifacts["ocr_boxes"] = str(boxes_path)

    timings["total_s"] = time.perf_counter() - total_started
    result = {
        "selected": best["name"],
        "output": _clean_output(best["pred"]),
        "candidates": [
            {
                "name": candidate["name"],
                "confidence": candidate["confidence"],
                "latency_s": candidate["latency_s"],
                "pred": candidate["pred"],
            }
            for candidate in candidates
        ],
        "crop": crop_info,
        "resize": {"policy": args.resize_policy},
        "timings": timings,
        "artifacts": artifacts,
        "debug": {"full_raw_text": full_timing.get("raw_text")},
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(result["output"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
