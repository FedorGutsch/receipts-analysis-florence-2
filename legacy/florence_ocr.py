"""Florence-2 OCR runner, isolated from the main environment.

Why a separate process?
------------------------
The Florence-2 checkpoint on Hugging Face ships remote code written for
transformers ~4.41-4.46. The repo's main `.venv` uses transformers 4.57.6 for
SmolVLM, where that remote code breaks on newer generation APIs. Native
Florence2 support in 4.57.6 also does not load this checkpoint's key layout.

The reliable setup is a small `.venv_florence` with transformers 4.46.3.
This module is meant to be executed by that interpreter. The main notebook
calls `run_batch()` which spawns the subprocess and returns plain JSON.

Usage:
    .venv_florence/bin/python florence_ocr.py \
        --input-json /tmp/florence_input.json \
        --output-json /tmp/florence_output.json \
        --tasks "<OCR>,<OCR_WITH_REGION>" \
        --tile-size 1024 --overlap 0.2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

# Do not silently fall back to MPS ops; this runner is CPU-only.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from PIL import Image

ROOT = Path(__file__).resolve().parent
def _default_florence_python() -> Path:
    if os.environ.get("FLORENCE_PYTHON"):
        return Path(os.environ["FLORENCE_PYTHON"])
    bin_dir = "Scripts" if sys.platform == "win32" else "bin"
    exe = "python.exe" if sys.platform == "win32" else "python"
    return ROOT / ".venv_florence" / bin_dir / exe


FLORENCE_PYTHON = _default_florence_python()
DEFAULT_MODEL_DIR = ROOT / "models" / "florence2" / "Florence-2-base-ft"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "florence_ocr"

# The checkpoint embeds these 1024 extra tokens but the tokenizer.json shipped
# with the repo does not list them. The order matters: it must match the
# original remote processor.
TASK_TOKENS = (
    ["<od>", "</od>", "<ocr>", "</ocr>"]
    + [f"<loc_{i}>" for i in range(1000)]
    + [
        "<cap>",
        "</cap>",
        "<ncap>",
        "</ncap>",
        "<dcap>",
        "</dcap>",
        "<grounding>",
        "</grounding>",
        "<seg>",
        "</seg>",
        "<sep>",
        "<region_cap>",
        "</region_cap>",
        "<region_to_desciption>",
        "</region_to_desciption>",
        "<proposal>",
        "</proposal>",
        "<poly>",
        "</poly>",
        "<and>",
    ]
)


@dataclass
class FlorenceBox:
    text: str
    quad: list[float] | None
    bbox: list[float]
    task: str
    tile: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_processor(model_dir: Path):
    # transformers 4.46 has no native Florence2Processor; the remote processor
    # adds the task/loc token inventory expected by the checkpoint.
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=True
    )


def load_florence(model_dir: Path = DEFAULT_MODEL_DIR, dtype: str = "float32"):
    """Load Florence-2 with transformers 4.46 remote code. CPU-only."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    processor = _build_processor(model_dir)
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype_map[dtype],
    )
    model.to("cpu").eval()
    load_s = time.perf_counter() - started
    return processor, model, load_s


def _quad_to_bbox(quad: list[float]) -> list[float]:
    xs = quad[0::2]
    ys = quad[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def _clean_text(value: Any) -> str:
    import re

    text = str(value)
    for token in ("</s>", "<s>", "<pad>", "<unk>", "<mask>"):
        text = text.replace(token, "")
    text = re.sub(r"<loc_\d+>", "", text)
    return " ".join(text.split()).strip()


def _valid_box(text_value: Any, bbox: list[float]) -> bool:
    text = _clean_text(text_value)
    if not text:
        return False
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    if width < 2 or height < 6 or width * height < 20:
        return False
    if text in {"-", "—", "_", ".", ",", ":", "|", "/", "\\", "~"}:
        return False
    if not any(ch.isalnum() for ch in text):
        return False
    return True


def _postprocess(processor, text: str, task: str, image_size: tuple[int, int]) -> list[FlorenceBox]:
    parsed = processor.post_process_generation(text, task=task, image_size=image_size)
    value = parsed.get(task)
    if value is None:
        return []
    if task == "<OCR>":
        return [FlorenceBox(text=_clean_text(value), quad=None, bbox=[0, 0, image_size[0], image_size[1]], task=task)]
    if task == "<OCR_WITH_REGION>":
        boxes: list[FlorenceBox] = []
        labels = value.get("labels", []) if isinstance(value, dict) else []
        quads = value.get("quad_boxes", []) if isinstance(value, dict) else []
        for text_value, quad in zip(labels, quads):
            quad = [float(v) for v in quad]
            bbox = _quad_to_bbox(quad)
            if not _valid_box(text_value, bbox):
                continue
            boxes.append(
                FlorenceBox(text=_clean_text(text_value), quad=quad, bbox=bbox, task=task)
            )
        return boxes
    # Other tasks are not used here; keep a text fallback.
    return [FlorenceBox(text=_clean_text(value), quad=None, bbox=[0, 0, image_size[0], image_size[1]], task=task)]


def run_single(
    processor,
    model,
    image: Image.Image,
    task: str,
    max_new_tokens: int = 512,
    num_beams: int = 1,
    tile: int | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
) -> tuple[list[FlorenceBox], dict[str, Any]]:
    import torch

    started = time.perf_counter()
    inputs = processor(text=task, images=image, return_tensors="pt")
    preprocess_s = time.perf_counter() - started
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=num_beams,
        )
    generate_s = time.perf_counter() - started
    text = processor.batch_decode(output, skip_special_tokens=False)[0]
    boxes = _postprocess(processor, text, task, image.size)
    ox, oy = offset
    if ox or oy:
        for box in boxes:
            if box.quad:
                box.quad = [v + (ox if i % 2 == 0 else oy) for i, v in enumerate(box.quad)]
                box.bbox = _quad_to_bbox(box.quad)
            else:
                box.bbox = [box.bbox[0] + ox, box.bbox[1] + oy, box.bbox[2] + ox, box.bbox[3] + oy]
    for box in boxes:
        box.tile = tile
    timing = {
        "preprocess_s": preprocess_s,
        "generate_s": generate_s,
        "new_tokens": int(output.shape[1] - inputs["input_ids"].shape[1]),
        "raw_text": text,
    }
    return boxes, timing


def _tiles(width: int, height: int, tile_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    if width <= tile_size and height <= tile_size:
        return [(0, 0, width, height)]
    stride = max(1, int(tile_size * (1 - overlap)))
    xs = list(range(0, max(1, width - tile_size + 1), stride)) or [0]
    ys = list(range(0, max(1, height - tile_size + 1), stride)) or [0]
    if xs[-1] + tile_size < width:
        xs.append(max(0, width - tile_size))
    if ys[-1] + tile_size < height:
        ys.append(max(0, height - tile_size))
    return [(x, y, min(x + tile_size, width), min(y + tile_size, height)) for y in ys for x in xs]


def _dedupe(boxes: list[FlorenceBox]) -> list[FlorenceBox]:
    """Remove duplicate text boxes coming from overlapping tiles."""
    from difflib import SequenceMatcher

    kept: list[FlorenceBox] = []
    for box in sorted(boxes, key=lambda b: (b.bbox[1], b.bbox[0], b.text)):
        duplicate = False
        for other in kept:
            text_sim = SequenceMatcher(None, box.text.lower(), other.text.lower()).ratio()
            ix1, iy1 = max(box.bbox[0], other.bbox[0]), max(box.bbox[1], other.bbox[1])
            ix2, iy2 = min(box.bbox[2], other.bbox[2]), min(box.bbox[3], other.bbox[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_box = max(1.0, (box.bbox[2] - box.bbox[0]) * (box.bbox[3] - box.bbox[1]))
            area_other = max(1.0, (other.bbox[2] - other.bbox[0]) * (other.bbox[3] - other.bbox[1]))
            iou = inter / max(1.0, area_box + area_other - inter)
            if text_sim >= 0.8 and (iou >= 0.35 or (abs(box.bbox[0] - other.bbox[0]) < 8 and abs(box.bbox[1] - other.bbox[1]) < 8)):
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def run_tiled(
    processor,
    model,
    image: Image.Image,
    task: str,
    tile_size: int = 1024,
    overlap: float = 0.2,
    max_new_tokens: int = 512,
    num_beams: int = 1,
) -> tuple[list[FlorenceBox], list[dict[str, Any]]]:
    boxes: list[FlorenceBox] = []
    timings: list[dict[str, Any]] = []
    for tile_id, (x1, y1, x2, y2) in enumerate(_tiles(image.width, image.height, tile_size, overlap)):
        crop = image.crop((x1, y1, x2, y2))
        tile_boxes, timing = run_single(
            processor,
            model,
            crop,
            task,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            tile=tile_id,
            offset=(x1, y1),
        )
        boxes.extend(tile_boxes)
        timings.append({"tile": tile_id, "bbox": [x1, y1, x2, y2], **timing})
    return _dedupe(boxes), timings


def _rss_mb() -> float:
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KB. Normalize.
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--tasks", default="<OCR>,<OCR_WITH_REGION>")
    parser.add_argument("--tile-size", type=int, default=0, help="0 = full image only")
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--dtype", default="float32")
    args = parser.parse_args(argv)

    input_data = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    processor, model, load_s = load_florence(Path(args.model_dir), dtype=args.dtype)

    results = {
        "model_dir": args.model_dir,
        "tasks": tasks,
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.num_beams,
        "load_s": load_s,
        "images": [],
    }
    for item in input_data:
        image_path = item["image_path"]
        image = Image.open(image_path).convert("RGB")
        image_result = {"index": item.get("index"), "image_path": image_path, "width": image.width, "height": image.height, "runs": []}
        for task in tasks:
            started = time.perf_counter()
            if args.tile_size and args.tile_size > 0:
                boxes, timings = run_tiled(
                    processor,
                    model,
                    image,
                    task,
                    tile_size=args.tile_size,
                    overlap=args.overlap,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=args.num_beams,
                )
                mode = f"tiled_{args.tile_size}"
            else:
                boxes, timing = run_single(
                    processor,
                    model,
                    image,
                    task,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=args.num_beams,
                )
                timings = [timing]
                mode = "full"
            total_s = time.perf_counter() - started
            image_result["runs"].append(
                {
                    "task": task,
                    "mode": mode,
                    "boxes": [b.as_dict() for b in boxes],
                    "timings": timings,
                    "total_s": total_s,
                    "rss_mb": _rss_mb(),
                }
            )
        results["images"].append(image_result)

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output_json}")
    return 0


# ---------------------------------------------------------------------------
# Main-environment wrapper
# ---------------------------------------------------------------------------


def run_batch(
    records: list[dict[str, Any]],
    tasks: tuple[str, ...] = ("<OCR>", "<OCR_WITH_REGION>"),
    tile_size: int = 0,
    overlap: float = 0.2,
    max_new_tokens: int = 512,
    num_beams: int = 1,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    timeout: int = 1800,
) -> dict[str, Any]:
    """Run Florence in `.venv_florence` and return the parsed JSON.

    Safe to call from the main `.venv` notebook: no Florence/transformers
    imports happen in the caller process.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_data = [
        {"index": record["index"], "image_path": str(record["image_file"])}
        for record in records
    ]
    tag = f"task-{'_'.join(t.strip('<>') for t in tasks)}-tile{tile_size}-beam{num_beams}"
    input_path = output_dir / f"input_{tag}.json"
    output_path = output_dir / f"output_{tag}.json"
    input_path.write_text(json.dumps(input_data, ensure_ascii=False, indent=2), encoding="utf-8")

    if not FLORENCE_PYTHON.exists():
        raise FileNotFoundError(
            f"Missing {FLORENCE_PYTHON}. Create it with: uv venv .venv_florence --python 3.13 "
            "&& uv pip install --python .venv_florence/bin/python torch torchvision "
            "'transformers==4.46.3' pillow safetensors sentencepiece einops timm"
        )
    cmd = [
        str(FLORENCE_PYTHON),
        str(Path(__file__).resolve()),
        "--input-json",
        str(input_path),
        "--output-json",
        str(output_path),
        "--tasks",
        ",".join(tasks),
        "--tile-size",
        str(tile_size),
        "--overlap",
        str(overlap),
        "--max-new-tokens",
        str(max_new_tokens),
        "--num-beams",
        str(num_beams),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if completed.returncode != 0:
        raise RuntimeError(
            "Florence runner failed\n"
            f"stdout:\n{completed.stdout[-2000:]}\n"
            f"stderr:\n{completed.stderr[-4000:]}"
        )
    return json.loads(output_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
