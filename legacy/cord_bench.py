"""Reusable helpers for the CORD small-VLM baseline experiments.

The notebook is the experiment log; this module keeps data loading, prompting,
JSON parsing, scoring, and model running out of the notebook cells so the same
logic can be reused by later optimization notebooks.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import re
import time
import warnings
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

# Must be set before importing torch. Unsupported MPS ops fall back to CPU
# instead of crashing the kernel; this can hurt latency, so keep it visible.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import psutil
import torch
from PIL import Image

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
IMAGES_DIR = ROOT / "cord" / "test" / "images"
LABELS_PATH = ROOT / "cord" / "test" / "labels.jsonl"
RESULTS_DIR = ROOT / "results"

SYSTEM_PROMPT = "You are a precise receipt information extraction engine."

PROMPT = """The image is an Indonesian receipt. Extract the line items and totals.

Return ONLY one valid JSON object with exactly this schema:
{
  "items": [
    {"name": "string", "qty": number or null, "unit_price": number or null, "amount": number or null}
  ],
  "subtotal": number or null,
  "tax": number or null,
  "total": number or null,
  "payment": {"cash": number or null, "change": number or null, "card": number or null}
}

Rules:
- Use null when a value is not visible.
- Copy numbers exactly as printed, without currency symbols.
- Do not invent items or values.
- Do not output markdown, comments, or explanations."""

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "smolvlm-256m": {
        "path": ROOT / "models" / "SmolVLM-256M-Instruct",
        "family": "smolvlm",
        "weights": "model.safetensors",
    },
    "smolvlm-500m": {
        "path": ROOT / "models" / "SmolVLM-500M-Instruct",
        "family": "smolvlm",
        "weights": "model.safetensors",
    },
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_records() -> list[dict[str, Any]]:
    """Load labels.jsonl and resolve the stale image_path by basename."""
    records: list[dict[str, Any]] = []
    for line in LABELS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        image_file = IMAGES_DIR / Path(raw["image_path"]).name
        if not image_file.exists():
            raise FileNotFoundError(f"Missing image for index {raw.get('index')}: {image_file}")
        records.append({**raw, "image_file": image_file})
    return records


def open_image(record: dict[str, Any]) -> Image.Image:
    return Image.open(record["image_file"]).convert("RGB")


def dataset_summary(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        im = Image.open(r["image_file"])
        truth = r["truth"]
        rows.append(
            {
                "index": r["index"],
                "image": Path(r["image_file"]).name,
                "width": im.width,
                "height": im.height,
                "items": len(truth.get("items") or []),
                "subtotal": truth.get("subtotal") is not None,
                "tax": truth.get("tax") is not None,
                "total": truth.get("total") is not None,
                "payment": any(v is not None for v in (truth.get("payment") or {}).values()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Prompting and JSON parsing
# ---------------------------------------------------------------------------


def build_messages(family: str) -> list[dict[str, Any]]:
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}
    if family == "smolvlm":
        # SmolVLM's chat template is trained on user/assistant turns; keep it simple.
        return [user]
    return [{"role": "system", "content": SYSTEM_PROMPT}, user]


def _balance_json(s: str) -> str:
    """Best-effort repair for truncated JSON (unclosed strings/brackets)."""
    stack: list[str] = []
    in_string = False
    escaped = False
    for ch in s:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]" and stack:
            stack.pop()
    if in_string:
        s += '"'
    s += "".join("}" if c == "{" else "]" for c in reversed(stack))
    return s


def _try_parse_json(s: str) -> dict[str, Any] | None:
    s = s.strip()
    if not s:
        return None
    try:
        value = json.loads(s)
    except Exception:
        # Python-style dicts are a common small-model failure mode.
        try:
            import ast

            py = re.sub(r"\btrue\b", "True", s)
            py = re.sub(r"\bfalse\b", "False", py)
            py = re.sub(r"\bnull\b", "None", py)
            value = ast.literal_eval(py)
        except Exception:
            try:
                value = json.loads(_balance_json(s))
            except Exception:
                return None
    return value if isinstance(value, dict) else None


def extract_json(text: str | None) -> dict[str, Any] | None:
    """Find and parse the first JSON object in a model response."""
    if not text:
        return None
    text = text.strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1)

    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    if start == -1:
        return None
    candidate = text[start:]

    try:
        value, _ = json.JSONDecoder().raw_decode(candidate)
        if isinstance(value, dict):
            return value
    except Exception:
        pass

    return _try_parse_json(candidate)


# ---------------------------------------------------------------------------
# Normalization and scoring
# ---------------------------------------------------------------------------


def norm_text(value: Any) -> str:
    if value is None:
        return ""
    value = str(value).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def parse_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    s = str(value).strip()
    if not s:
        return None
    s = s.replace("\u00a0", " ").replace("Rp", "").replace("rp", "")
    s = re.sub(r"[^\d,.\-]", "", s)
    if not s or s in {"-", ".", ","}:
        return None

    negative = s.startswith("-")
    s = s.lstrip("-")

    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        frac = s.split(",")[-1]
        s = s.replace(",", "." if len(frac) in (1, 2) else "")
    elif s.count(".") > 1:
        s = s.replace(".", "")

    try:
        number = float(s)
    except ValueError:
        return None
    return -number if negative else number


def close_number(a: float | None, b: float | None, rel: float = 0.01, abs_tol: float = 0.01) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def _get_path(data: Any, path: tuple[str, ...]) -> Any:
    cur = data
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _as_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def canonicalize_prediction(pred: dict[str, Any] | None) -> dict[str, Any] | None:
    """Map common CORD-style schemas onto the normalized target schema.

    SmolVLM often emits the raw CORD `gt_parse` shape (`menu`, `sub_total`,
    `total.total_price`, ...) even when asked for the normalized schema. Strict
    scoring correctly treats that as schema failure; this adapter measures how
    much of the information is still recoverable.
    """
    if not isinstance(pred, dict):
        return None

    items_value = pred.get("items")
    if isinstance(items_value, list):
        raw_items = items_value
    elif isinstance(items_value, dict):
        raw_items = [items_value]
    else:
        menu = pred.get("menu")
        raw_items = menu if isinstance(menu, list) else ([menu] if isinstance(menu, dict) else [])

    items: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        items.append(
            {
                "name": item.get("name", item.get("nm")),
                "qty": item.get("qty", item.get("cnt")),
                "unit_price": item.get("unit_price", item.get("unitprice", item.get("price"))),
                "amount": item.get("amount", item.get("itemsubtotal", item.get("price"))),
            }
        )

    sub_total = pred.get("sub_total") if isinstance(pred.get("sub_total"), dict) else {}
    total_value = pred.get("total")
    total_obj = total_value if isinstance(total_value, dict) else {}

    payment_value = pred.get("payment")
    payment = payment_value if isinstance(payment_value, dict) else {}

    return {
        "items": items,
        "subtotal": pred.get("subtotal", sub_total.get("subtotal_price")),
        "tax": pred.get("tax", pred.get("tax_price", sub_total.get("tax_price"))),
        "total": total_value if not isinstance(total_value, dict) else total_obj.get("total_price"),
        "payment": {
            "cash": payment.get("cash", total_obj.get("cashprice")),
            "change": payment.get("change", total_obj.get("changeprice")),
            "card": payment.get("card", total_obj.get("creditcardprice")),
        },
    }


def match_items(
    gt_items: list[dict[str, Any]], pred_items: list[dict[str, Any]]
) -> tuple[list[tuple[int, int]], int, int]:
    candidates: list[tuple[float, int, int]] = []
    for i, gt in enumerate(gt_items):
        gname = norm_text(gt.get("name"))
        gamount = parse_number(gt.get("amount"))
        for j, pred in enumerate(pred_items):
            pname = norm_text(pred.get("name"))
            pam = parse_number(pred.get("amount"))
            similarity = SequenceMatcher(None, gname, pname).ratio() if gname and pname else 0.0
            # CORD sometimes leaves item amounts null (e.g. zero-priced
            # sub-items); match those by name instead of requiring amount=None.
            amount_ok = gamount is None or (
                pam is not None and close_number(gamount, pam)
            )
            if similarity >= 0.65 and amount_ok:
                candidates.append((similarity, i, j))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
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
    """Field-level score against the normalized `truth` object."""
    base = {
        "json_ok": False,
        "schema_ok": False,
        "item_precision": 0.0,
        "item_recall": 0.0,
        "item_f1": 0.0,
        "scalar_correct": 0,
        "scalar_total": 0,
        "scalar_acc": 0.0,
        "item_field_correct": 0,
        "item_field_total": 0,
        "item_field_acc": 0.0,
        "total_ok": False,
        "payment_ok": False,
        "core_exact": False,
        "null_false_positives": 0,
    }
    if not isinstance(pred, dict):
        return base

    base["json_ok"] = True
    base["schema_ok"] = isinstance(pred.get("items"), (list, dict)) and "total" in pred and "payment" in pred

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

    item_field_correct = 0
    item_field_total = 0
    for gi, pi in matches:
        gt_item = gt_items[gi]
        pred_item = pred_items[pi]
        for field in ("name", "qty", "unit_price", "amount"):
            gt_value = gt_item.get(field)
            if gt_value is None:
                continue
            item_field_total += 1
            if field == "name":
                if norm_text(gt_value) == norm_text(pred_item.get(field)):
                    item_field_correct += 1
            elif close_number(parse_number(gt_value), parse_number(pred_item.get(field))):
                item_field_correct += 1

    gt_total = parse_number(truth.get("total"))
    pred_total = parse_number(pred.get("total"))
    total_ok = (gt_total is None and pred_total is None) or close_number(gt_total, pred_total)

    gt_payment = truth.get("payment") or {}
    pred_payment = pred.get("payment") if isinstance(pred.get("payment"), dict) else {}
    gt_payment_fields = {k: v for k, v in gt_payment.items() if v is not None}
    if gt_payment_fields:
        payment_ok = all(
            close_number(parse_number(gt_value), parse_number(pred_payment.get(key)))
            for key, gt_value in gt_payment_fields.items()
        )
    else:
        payment_ok = all(v is None for v in pred_payment.values())

    scalar_acc = scalar_correct / scalar_total if scalar_total else 1.0
    item_field_acc = item_field_correct / item_field_total if item_field_total else 1.0

    base.update(
        {
            "item_precision": precision,
            "item_recall": recall,
            "item_f1": f1,
            "scalar_correct": scalar_correct,
            "scalar_total": scalar_total,
            "scalar_acc": scalar_acc,
            "item_field_correct": item_field_correct,
            "item_field_total": item_field_total,
            "item_field_acc": item_field_acc,
            "total_ok": total_ok,
            "payment_ok": payment_ok,
            "core_exact": f1 >= 1.0 and scalar_acc >= 1.0 and total_ok and payment_ok,
            "null_false_positives": null_fp,
        }
    )
    return base


def aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    total_mask = df["gt_total_nonnull"].astype(bool)
    payment_mask = df["gt_payment_nonnull"].astype(bool)
    return {
        "n": int(len(df)),
        "json_valid_rate": float(df["json_ok"].mean()),
        "schema_rate": float(df["schema_ok"].mean()),
        "item_precision": float(df["item_precision"].mean()),
        "item_recall": float(df["item_recall"].mean()),
        "item_f1": float(df["item_f1"].mean()),
        "scalar_acc": float(df["scalar_correct"].sum() / max(1, df["scalar_total"].sum())),
        "item_field_acc": float(df["item_field_correct"].sum() / max(1, df["item_field_total"].sum())),
        "total_acc": float(df.loc[total_mask, "total_ok"].mean()) if total_mask.any() else None,
        "payment_acc": float(df.loc[payment_mask, "payment_ok"].mean()) if payment_mask.any() else None,
        "core_exact_rate": float(df["core_exact"].mean()),
        "lenient_json_valid_rate": float(df["lenient_json_ok"].mean()),
        "lenient_schema_rate": float(df["lenient_schema_ok"].mean()),
        "lenient_item_precision": float(df["lenient_item_precision"].mean()),
        "lenient_item_recall": float(df["lenient_item_recall"].mean()),
        "lenient_item_f1": float(df["lenient_item_f1"].mean()),
        "lenient_scalar_acc": float(
            df["lenient_scalar_correct"].sum() / max(1, df["lenient_scalar_total"].sum())
        ),
        "lenient_item_field_acc": float(
            df["lenient_item_field_correct"].sum() / max(1, df["lenient_item_field_total"].sum())
        ),
        "lenient_total_acc": float(df.loc[total_mask, "lenient_total_ok"].mean())
        if total_mask.any()
        else None,
        "lenient_payment_acc": float(df.loc[payment_mask, "lenient_payment_ok"].mean())
        if payment_mask.any()
        else None,
        "lenient_core_exact_rate": float(df["lenient_core_exact"].mean()),
        "latency_mean_s": float(df["latency_s"].mean()),
        "latency_median_s": float(df["latency_s"].median()),
        "preprocess_median_s": float(df["preprocess_s"].median()),
        "generate_median_s": float(df["generate_s"].median()),
        "tokens_per_s": float(df["new_tokens"].sum() / max(1e-9, df["generate_s"].sum())),
        "peak_mem_gb": float(df["peak_mem_gb"].max()),
        "hit_max_tokens_rate": float(df["hit_max_tokens"].mean()),
    }


# ---------------------------------------------------------------------------
# Model execution
# ---------------------------------------------------------------------------


def environment_info() -> dict[str, Any]:
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
    }


def load_model(name: str) -> tuple[Any, Any, dict[str, Any], float]:
    spec = MODEL_SPECS[name]
    started = time.perf_counter()

    if spec["family"] == "smolvlm":
        from transformers import AutoModelForVision2Seq, AutoProcessor

        processor_kwargs: dict[str, Any] = {}
        if spec.get("longest_edge"):
            processor_kwargs["size"] = {"longest_edge": spec["longest_edge"]}
        processor = AutoProcessor.from_pretrained(
            spec["path"], local_files_only=True, **processor_kwargs
        )
        model = AutoModelForVision2Seq.from_pretrained(
            spec["path"],
            dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        )
    else:
        raise ValueError(f"Unknown model family: {spec['family']}")

    model.to("mps").eval()
    load_s = time.perf_counter() - started
    return processor, model, spec, load_s


def generate_one(
    processor: Any,
    model: Any,
    family: str,
    image: Image.Image,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    messages = build_messages(family)
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    inputs = {key: value.to("mps") for key, value in inputs.items()}

    torch.mps.synchronize()
    preprocess_s = 0.0  # processor time is measured below; kept for schema clarity
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    torch.mps.synchronize()
    generate_s = time.perf_counter() - started

    new_tokens = int(output.shape[1] - inputs["input_ids"].shape[1])
    raw = processor.batch_decode(
        output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )[0]
    return {
        "raw": raw,
        "preprocess_s": preprocess_s,
        "generate_s": generate_s,
        "latency_s": preprocess_s + generate_s,
        "new_tokens": new_tokens,
        "hit_max_tokens": new_tokens >= max_new_tokens,
        "peak_mem_gb": torch.mps.driver_allocated_memory() / 1e9,
    }


def run_model(
    name: str,
    records: list[dict[str, Any]],
    max_new_tokens: int = 384,
    warmup: bool = True,
    save: bool = True,
) -> dict[str, Any]:
    """Run one model over the dataset, score it, and optionally save the run."""
    spec = MODEL_SPECS[name]
    processor, model, spec, load_s = load_model(name)
    rows: list[dict[str, Any]] = []
    try:
        if warmup and records:
            generate_one(processor, model, spec["family"], open_image(records[0]), max_new_tokens)

        for record in records:
            image = open_image(record)
            # Include preprocessing in the measured latency for a fair end-to-end number.
            t0 = time.perf_counter()
            messages = build_messages(spec["family"])
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=text, images=[image], return_tensors="pt")
            inputs = {key: value.to("mps") for key, value in inputs.items()}
            torch.mps.synchronize()
            preprocess_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            torch.mps.synchronize()
            generate_s = time.perf_counter() - t1

            new_tokens = int(output.shape[1] - inputs["input_ids"].shape[1])
            raw = processor.batch_decode(
                output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )[0]
            pred = extract_json(raw)
            metrics = score_receipt(record["truth"], pred)
            lenient_metrics = score_receipt(record["truth"], canonicalize_prediction(pred))
            truth = record["truth"]
            payment = truth.get("payment") or {}
            rows.append(
                {
                    "index": record["index"],
                    "image": Path(record["image_file"]).name,
                    "raw": raw,
                    "pred": pred,
                    "pred_canonicalized": canonicalize_prediction(pred),
                    **metrics,
                    **{f"lenient_{key}": value for key, value in lenient_metrics.items()},
                    "gt_total_nonnull": truth.get("total") is not None,
                    "gt_payment_nonnull": any(v is not None for v in payment.values()),
                    "preprocess_s": preprocess_s,
                    "generate_s": generate_s,
                    "latency_s": preprocess_s + generate_s,
                    "new_tokens": new_tokens,
                    "hit_max_tokens": new_tokens >= max_new_tokens,
                    "peak_mem_gb": torch.mps.driver_allocated_memory() / 1e9,
                }
            )
            print(
                f"[{name}] {record['index']:02d} {Path(record['image_file']).name} "
                f"json={metrics['json_ok']} f1={metrics['item_f1']:.2f} "
                f"lat={preprocess_s + generate_s:.2f}s"
            )
    finally:
        del model
        del processor
        gc.collect()
        torch.mps.empty_cache()

    weights_path = Path(spec["path"]) / spec.get("weights", "model.safetensors")
    run = {
        "run_id": f"pytorch-{name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": name,
        "spec": {k: (str(v) if isinstance(v, Path) else v) for k, v in spec.items()},
        "max_new_tokens": max_new_tokens,
        "prompt": PROMPT,
        "system_prompt": SYSTEM_PROMPT,
        "load_s": load_s,
        "weights_gb": round(weights_path.stat().st_size / 1e9, 3) if weights_path.exists() else None,
        "environment": environment_info(),
        "rows": rows,
        "aggregate": aggregate_rows(rows),
    }
    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / f"{run['run_id']}.json"
        out_path.write_text(json.dumps(run, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"saved {out_path}")
    return run
