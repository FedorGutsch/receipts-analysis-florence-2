#!/usr/bin/env python
"""Convert the local Florence-2 checkpoint to OpenVINO IR.

Uses the official OpenVINO Florence-2 notebook helper as the conversion path.
The helper renames modeling_florence2.py in the checkpoint it loads, so this
script always works on a temporary copy/hardlink tree.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts" / "vendor"))

from ov_florence2_helper import convert_florence2  # noqa: E402


def link_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def package_versions() -> dict[str, str]:
    import importlib.metadata

    result = {}
    for package in ("openvino", "nncf", "torch", "transformers"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "missing"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default=str(BASE_DIR / "legacy" / "models" / "florence2" / "Florence-2-base-ft"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(BASE_DIR / "models" / "ov" / "florence2-base-ft" / "fp32"),
    )
    parser.add_argument("--work-dir", default=str(BASE_DIR / "models" / "export-work"))
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args(argv)

    source = Path(args.model_dir).resolve()
    output = Path(args.output_dir).resolve()
    work = Path(args.work_dir).resolve()
    if not (source / "model.safetensors").is_file():
        raise SystemExit(f"Missing checkpoint weights: {source / 'model.safetensors'}")
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    print(f"staging checkpoint: {source} -> {work}")
    shutil.copytree(source, work, dirs_exist_ok=True, copy_function=link_or_copy)
    print(f"converting to IR: {output}")
    convert_florence2(str(source), output, orig_model_dir=work)

    files = []
    for path in sorted(output.iterdir()):
        if path.is_file():
            files.append({"name": path.name, "size_bytes": path.stat().st_size})
    manifest = {
        "profile": "ov-fp32",
        "engine": "openvino",
        "precision": "fp32",
        "source_checkpoint": str(source),
        "created_at": datetime.now(UTC).isoformat(),
        "versions": package_versions(),
        "files": files,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    print(f"done: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
