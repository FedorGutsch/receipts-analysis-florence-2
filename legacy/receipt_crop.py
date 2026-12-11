"""Classical-CV receipt detector and crop/perspective corrector.

No deep learning. The receipt is a bright, roughly rectangular region on a
darker background. We threshold, take the largest contour, fit a min-area
rectangle, score candidates, and warp the quadrilateral to a rectangle.

This is the OpenCV baseline before considering a trained segmentation model.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "results" / "receipt_crop"


@dataclass
class ReceiptCropResult:
    method: str
    threshold: float
    bbox: list[float]
    quad: list[list[float]]
    contour_area_ratio: float
    rect_area_ratio: float
    rectangularity: float
    score: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _order_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()
    ordered[0] = points[np.argmin(sums)]  # top-left
    ordered[2] = points[np.argmax(sums)]  # bottom-right
    ordered[1] = points[np.argmin(diffs)]  # top-right
    ordered[3] = points[np.argmax(diffs)]  # bottom-left
    return ordered


def _score_candidate(contour_area: float, rect_area: float, image_area: float, rectangularity: float) -> float:
    contour_ratio = contour_area / max(1.0, image_area)
    rect_ratio = rect_area / max(1.0, image_area)
    if rect_ratio < 0.12 or rect_ratio > 0.95:
        return -1.0
    # Prefer a large but not full-frame rectangle with good rectangularity.
    size_score = 1.0 - abs(rect_ratio - 0.70)
    return 0.55 * rectangularity + 0.45 * size_score


def detect_receipt_cv(image: Image.Image) -> tuple[ReceiptCropResult | None, np.ndarray]:
    """Return the best receipt quad and the binary mask used to find it."""
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    h, w = gray.shape
    image_area = float(h * w)

    otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresholds = sorted(set([float(otsu), 90.0, 100.0, 105.0, 110.0, 115.0, 120.0, 130.0]))

    best: ReceiptCropResult | None = None
    best_mask = np.zeros_like(gray)
    kernel = np.ones((31, 31), np.uint8)

    for threshold in thresholds:
        _, mask = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        contour_area = float(cv2.contourArea(contour))
        if contour_area < image_area * 0.08:
            continue
        rect = cv2.minAreaRect(contour)
        (rw, rh) = rect[1]
        rect_area = float(rw * rh)
        if rect_area <= 0:
            continue
        rectangularity = contour_area / rect_area
        score = _score_candidate(contour_area, rect_area, image_area, rectangularity)
        if score <= 0:
            continue
        box = cv2.boxPoints(rect)
        box = _order_points(box)
        x1, y1 = box.min(axis=0)
        x2, y2 = box.max(axis=0)
        result = ReceiptCropResult(
            method="opencv_threshold_contour",
            threshold=threshold,
            bbox=[float(x1), float(y1), float(x2), float(y2)],
            quad=box.tolist(),
            contour_area_ratio=contour_area / image_area,
            rect_area_ratio=rect_area / image_area,
            rectangularity=rectangularity,
            score=score,
        )
        if best is None or result.score > best.score:
            best = result
            best_mask = mask

    return best, best_mask


def crop_receipt(image: Image.Image, result: ReceiptCropResult, padding: float = 0.02) -> Image.Image:
    """Perspective-warp the detected quad into a rectangle, with padding."""
    if result is None:
        return image.copy()
    rgb = np.array(image.convert("RGB"))
    quad = np.array(result.quad, dtype=np.float32)
    tl, tr, br, bl = quad
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 20 or height < 20:
        return image.copy()
    pad_w = int(width * padding)
    pad_h = int(height * padding)
    width += 2 * pad_w
    height += 2 * pad_h
    dst = np.array(
        [[pad_w, pad_h], [pad_w + width - 2 * pad_w, pad_h], [pad_w + width - 2 * pad_w, pad_h + height - 2 * pad_h], [pad_w, pad_h + height - 2 * pad_h]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(rgb, matrix, (width, height), flags=cv2.INTER_CUBIC)
    return Image.fromarray(warped)


def draw_detection(image: Image.Image, result: ReceiptCropResult | None) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    if result is None:
        draw.text((10, 10), "no receipt found", fill=(255, 0, 0))
        return canvas
    quad = [tuple(point) for point in result.quad]
    draw.line(quad + [quad[0]], fill=(255, 0, 0), width=4)
    for index, (x, y) in enumerate(quad):
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 0, 0))
        draw.text((x + 7, y + 5), f"{index}", fill=(255, 0, 0))
    draw.text((10, 10), f"score={result.score:.2f} threshold={result.threshold:.0f}", fill=(255, 0, 0))
    return canvas


def detect_and_crop(image: Image.Image, padding: float = 0.02) -> tuple[Image.Image, ReceiptCropResult | None, Image.Image]:
    result, _ = detect_receipt_cv(image)
    cropped = crop_receipt(image, result, padding=padding)
    overlay = draw_detection(image, result)
    return cropped, result, overlay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--padding", type=float, default=0.02)
    args = parser.parse_args(argv)

    image = Image.open(args.image).convert("RGB")
    cropped, result, overlay = detect_and_crop(image, padding=args.padding)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    overlay_path = out_dir / f"{stem}_detection.png"
    crop_path = out_dir / f"{stem}_crop.png"
    overlay.save(overlay_path)
    cropped.save(crop_path)
    (out_dir / f"{stem}_detection.json").write_text(
        json.dumps(result.as_dict() if result else None, indent=2), encoding="utf-8"
    )
    print(json.dumps({"crop": str(crop_path), "overlay": str(overlay_path), "result": result.as_dict() if result else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
