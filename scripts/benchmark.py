#!/usr/bin/env python
from __future__ import annotations

import argparse
import contextlib
import html
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from receipts.config import get_settings  # noqa: E402
from receipts.domain.ports import BenchmarkSummary, OcrRequest  # noqa: E402
from receipts.domain.profile import InferenceProfile  # noqa: E402
from receipts.infrastructure.benchmark.plots import render_all  # noqa: E402
from receipts.infrastructure.benchmark.scoring import aggregate, score_receipt  # noqa: E402
from receipts.infrastructure.db.repositories import SqlBenchmarkRepository  # noqa: E402
from receipts.infrastructure.db.session import session_scope  # noqa: E402
from receipts.infrastructure.ocr.factory import build_ocr_engine  # noqa: E402

PROFILES = {
    "mock": InferenceProfile("mock", "fp32", "adaptive"),
    "pytorch-fp32": InferenceProfile("pytorch", "fp32", "adaptive"),
    "ov-fp32": InferenceProfile("openvino", "fp32", "adaptive"),
    "ov-fp16": InferenceProfile("openvino", "fp16", "adaptive"),
    "ov-int8": InferenceProfile("openvino", "int8", "adaptive"),
    "ov-int4": InferenceProfile("openvino", "int4", "adaptive"),
}


class RssSampler:
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak_bytes = 0
        self._running = False
        self._thread = None

    def start(self) -> None:
        self._running = True
        self.peak_bytes = 0
        self._thread = __import__("threading").Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1)
        return self.peak_bytes / (1024 * 1024)

    def _run(self) -> None:
        process = psutil.Process()
        while self._running:
            total = 0
            try:
                total += process.memory_info().rss
                for child in process.children(recursive=True):
                    with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                        total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self.peak_bytes = max(self.peak_bytes, total)
            time.sleep(self.interval)


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def load_dataset(limit: int | None = None) -> list[dict[str, Any]]:
    labels = BASE_DIR / "legacy" / "cord" / "test" / "labels.jsonl"
    images = BASE_DIR / "legacy" / "cord" / "test" / "images"
    records = []
    for line in labels.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        image = images / Path(raw["image_path"]).name
        if not image.is_file():
            continue
        records.append({"index": raw["index"], "image": image, "truth": raw["truth"]})
    if limit:
        records = records[:limit]
    return records


def model_size_mb(profile_key: str, settings) -> float:
    if profile_key == "mock":
        return 0.0
    if profile_key == "pytorch-fp32":
        path = (
            BASE_DIR
            / "legacy"
            / "models"
            / "florence2"
            / "Florence-2-base-ft"
            / "model.safetensors"
        )
        return round(path.stat().st_size / (1024 * 1024), 1) if path.is_file() else 0.0
    precision = profile_key.removeprefix("ov-")
    directory = settings.openvino_model_dir / precision
    if not directory.is_dir():
        return 0.0
    total = sum(path.stat().st_size for path in directory.glob("*.bin"))
    return round(total / (1024 * 1024), 1)


def engine_available(profile_key: str, settings) -> tuple[bool, str | None]:
    if profile_key == "mock":
        return True, None
    if profile_key == "pytorch-fp32":
        if not settings.legacy_python.is_file():
            return False, f"missing {settings.legacy_python}"
        if not settings.florence_python.is_file():
            return False, f"missing {settings.florence_python}"
        return True, None
    precision = profile_key.removeprefix("ov-")
    if not settings.openvino_python.is_file():
        return False, f"missing {settings.openvino_python}"
    model_dir = settings.openvino_model_dir / precision
    if not (model_dir / "encoder.xml").is_file():
        return False, f"missing OpenVINO IR {model_dir}"
    return True, None


def run_profile(
    profile_key: str,
    records: list[dict[str, Any]],
    resize_policy: str,
    settings,
    run_dir: Path,
    repeats: int,
    keep_artifacts: bool,
) -> dict[str, Any]:
    available, reason = engine_available(profile_key, settings)
    if not available:
        return {
            "profile": profile_key,
            "resize_policy": resize_policy,
            "status": "skipped",
            "metrics": {},
            "error": reason,
        }
    base = PROFILES[profile_key]
    profile = InferenceProfile(base.engine, base.precision, resize_policy)
    engine = build_ocr_engine(settings, base.engine)
    per_image = []
    latencies: list[float] = []
    peak_rss = 0.0
    output_root = run_dir / "runs" / profile_key / resize_policy
    output_root.mkdir(parents=True, exist_ok=True)

    for record in records:
        scores = []
        image_latencies = []
        last_payload = None
        for _attempt in range(max(1, repeats)):
            with tempfile.TemporaryDirectory(prefix="bench-", dir=output_root) as tmp:
                output_dir = Path(tmp)
                sampler = RssSampler()
                sampler.start()
                started = time.perf_counter()
                try:
                    result = engine.process(
                        OcrRequest(
                            image_path=record["image"],
                            output_dir=output_dir,
                            profile=profile,
                            max_new_tokens=settings.max_new_tokens,
                        )
                    )
                    elapsed = time.perf_counter() - started
                    last_payload = result.payload
                    scores.append(score_receipt(record["truth"], result.payload))
                    image_latencies.append(elapsed)
                except Exception as exc:
                    return {
                        "profile": profile_key,
                        "resize_policy": resize_policy,
                        "status": "failed",
                        "metrics": {},
                        "error": f"{record['image'].name}: {exc}",
                        "per_image": per_image,
                    }
                finally:
                    peak_rss = max(peak_rss, sampler.stop())
                if not keep_artifacts:
                    shutil.rmtree(output_dir, ignore_errors=True)
        if not scores:
            continue
        latencies.extend(image_latencies)
        per_image.append(
            {
                "index": record["index"],
                "image": record["image"].name,
                "latency_s": statistics.median(image_latencies),
                "score": scores[0],
                "payload": last_payload,
            }
        )

    if not per_image:
        return {
            "profile": profile_key,
            "resize_policy": resize_policy,
            "status": "failed",
            "metrics": {},
            "error": "no image completed",
            "per_image": [],
        }
    scored = [row["score"] for row in per_image]
    metrics = aggregate(scored)
    metrics.update(
        {
            "latency_p50_s": round(percentile(latencies, 0.50), 3),
            "latency_p95_s": round(percentile(latencies, 0.95), 3),
            "latency_mean_s": round(statistics.fmean(latencies), 3),
            "peak_rss_mb": round(peak_rss, 1),
            "model_size_mb": model_size_mb(profile_key, settings),
        }
    )
    return {
        "profile": profile_key,
        "resize_policy": resize_policy,
        "status": "completed",
        "metrics": metrics,
        "error": None,
        "per_image": per_image,
    }


def render_report(metrics: dict[str, Any], run_dir: Path, plots: list[str]) -> str:
    rows = [row for row in metrics["rows"] if row["status"] == "completed"]
    table_rows = []
    for row in rows:
        m = row["metrics"]
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(row['profile'])}</td>"
            f"<td>{html.escape(row['resize_policy'])}</td>"
            f"<td>{m.get('core_exact_count', 0)}/{m.get('n', 0)}</td>"
            f"<td>{m.get('item_f1', 0):.3f}</td>"
            f"<td>{m.get('latency_p50_s', 0):.3f}</td>"
            f"<td>{m.get('latency_p95_s', 0):.3f}</td>"
            f"<td>{m.get('peak_rss_mb', 0):.1f}</td>"
            f"<td>{m.get('model_size_mb', 0):.1f}</td>"
            "</tr>"
        )
    images = "".join(
        f'<figure><img src="{name}" alt="{name}"><figcaption>{name}</figcaption></figure>'
        for name in plots
    )
    report = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Benchmark {html.escape(metrics["run_id"])}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 20px;color:#20231f}}
table{{border-collapse:collapse;width:100%;margin:20px 0}}th,td{{border-bottom:1px solid #ddd;padding:8px;text-align:left}}
figure{{display:inline-block;width:48%;vertical-align:top;margin:1%}}img{{width:100%;border:1px solid #ddd;border-radius:8px}}
.warn{{background:#fff2d5;padding:12px;border-radius:8px}}</style></head><body>
<h1>Receipt benchmark</h1>
<p>{html.escape(metrics["platform"])} / {html.escape(metrics["arch"])} · {html.escape(metrics["purpose"])}</p>
{'<p class="warn">ARM/dev smoke: not for final conclusions.</p>' if metrics["purpose"] == "dev-smoke" else ""}
<table><thead><tr><th>Profile</th><th>Resize</th><th>Core exact</th><th>Item F1</th><th>p50 s</th><th>p95 s</th><th>Peak RSS MB</th><th>Model MB</th></tr></thead>
<tbody>{"".join(table_rows)}</tbody></table>{images}</body></html>"""
    (run_dir / "report.html").write_text(report, encoding="utf-8")
    return "report.html"


def save_run_to_db(metrics: dict[str, Any], run_dir: Path) -> None:
    try:
        session = session_scope()
        repo = SqlBenchmarkRepository(session)
        rows = []
        for row in metrics["rows"]:
            rows.append(
                {
                    "profile": row["profile"],
                    "resize_policy": row["resize_policy"],
                    "status": row["status"],
                    "metrics": row.get("metrics", {}),
                    "error": row.get("error"),
                }
            )
        summary = BenchmarkSummary(
            id=metrics["run_id"],
            platform=metrics["platform"],
            arch=metrics["arch"],
            purpose=metrics["purpose"],
            status="completed",
            dataset=metrics["dataset"],
            created_at=metrics["created_at"],
            metrics=metrics["summary"],
            artifacts=metrics["artifacts"],
        )
        repo.add_run(summary, rows)
        session.close()
    except Exception as exc:
        print(f"warning: could not save benchmark to DB: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", default="mock,pytorch-fp32,ov-fp32,ov-fp16,ov-int8,ov-int4")
    parser.add_argument("--resize-policies", default="fixed,adaptive")
    parser.add_argument("--dataset", default="legacy/cord/test (10 images)")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--purpose", default=None)
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument("--save-db", action="store_true")
    parser.add_argument("--render-only", default=None)
    args = parser.parse_args(argv)

    settings = get_settings()
    machine = platform.machine().lower()
    system = platform.system().lower()
    if args.purpose:
        purpose = args.purpose
    elif system == "darwin" and machine == "arm64":
        purpose = "dev-smoke"
    elif system == "linux" and machine in {"x86_64", "amd64"}:
        purpose = "benchmark"
    else:
        purpose = "manual"

    if args.render_only:
        run_dir = Path(args.render_only)
        if run_dir.name == "latest":
            run_dir = run_dir.resolve()
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        plots = render_all(
            [
                row["metrics"] | {"profile": row["profile"], "resize_policy": row["resize_policy"]}
                for row in metrics["rows"]
                if row["status"] == "completed"
            ],
            run_dir,
        )
        metrics["artifacts"] = {"plots": plots, "report": "report.html"}
        render_report(metrics, run_dir, plots)
        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"rendered {run_dir}")
        return 0

    run_id = f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{system}-{machine}"
    run_dir = Path(args.output) if args.output else settings.benchmark_results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    records = load_dataset(args.limit)
    profile_keys = [value.strip() for value in args.profiles.split(",") if value.strip()]
    resize_policies = [value.strip() for value in args.resize_policies.split(",") if value.strip()]
    rows = []
    for profile_key in profile_keys:
        if profile_key not in PROFILES:
            rows.append(
                {
                    "profile": profile_key,
                    "resize_policy": "-",
                    "status": "skipped",
                    "error": "unknown profile",
                    "metrics": {},
                }
            )
            continue
        for resize_policy in resize_policies:
            print(f"[{profile_key}/{resize_policy}] running {len(records)} images")
            row = run_profile(
                profile_key,
                records,
                resize_policy,
                settings,
                run_dir,
                args.repeats,
                args.keep_artifacts,
            )
            rows.append(row)
            if row["status"] == "completed":
                m = row["metrics"]
                print(
                    f"  core={m['core_exact_count']}/{m['n']} f1={m['item_f1']:.3f} "
                    f"p50={m['latency_p50_s']:.3f}s rss={m['peak_rss_mb']:.0f}MB"
                )
            else:
                print(f"  skipped/failed: {row.get('error')}")

    completed = [row for row in rows if row["status"] == "completed"]
    summary = {
        "profiles": len(completed),
        "best_core_exact": max(
            (row["metrics"]["core_exact_rate"] for row in completed), default=0.0
        ),
        "best_latency_s": min((row["metrics"]["latency_p50_s"] for row in completed), default=0.0),
        "note": "10 CORD images are a pilot; use a larger labeled set for final conclusions.",
    }
    metrics = {
        "run_id": run_dir.name,
        "platform": f"{platform.system()} {platform.release()}",
        "arch": machine,
        "purpose": purpose,
        "dataset": args.dataset,
        "created_at": datetime.now(UTC).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "cpu": platform.processor(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        },
        "summary": summary,
        "rows": rows,
        "artifacts": {},
    }
    plot_rows = [
        row["metrics"]
        | {"profile": row["profile"], "resize_policy": row["resize_policy"], "color_index": index}
        for index, row in enumerate(completed)
    ]
    plots = render_all(plot_rows, run_dir)
    report = render_report(metrics, run_dir, plots)
    metrics["artifacts"] = {"plots": plots, "report": report}
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "summary.csv").write_text(
        "profile,resize_policy,status,core_exact_rate,item_f1,latency_p50_s,latency_p95_s,peak_rss_mb,model_size_mb\n"
        + "\n".join(
            ",".join(
                str(value)
                for value in (
                    row["profile"],
                    row["resize_policy"],
                    row["status"],
                    row.get("metrics", {}).get("core_exact_rate", ""),
                    row.get("metrics", {}).get("item_f1", ""),
                    row.get("metrics", {}).get("latency_p50_s", ""),
                    row.get("metrics", {}).get("latency_p95_s", ""),
                    row.get("metrics", {}).get("peak_rss_mb", ""),
                    row.get("metrics", {}).get("model_size_mb", ""),
                )
            )
            for row in rows
        ),
        encoding="utf-8",
    )
    latest = settings.benchmark_results_dir / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        os.symlink(run_dir.name, latest, target_is_directory=True)
    except OSError:
        pass
    if args.save_db:
        save_run_to_db(metrics, run_dir)
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
