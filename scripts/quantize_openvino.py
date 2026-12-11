#!/usr/bin/env python
"""Create fp16/int8/int4 OpenVINO IR variants from the fp32 IR.

fp16 uses OpenVINO serialization compression. int8/int4 use NNCF weight-only
compression. Unsupported submodels are copied unchanged and recorded in the
manifest, so a profile name never hides the real mix of precisions.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import openvino as ov

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "scripts" / "vendor"))


def package_versions() -> dict[str, str]:
    import importlib.metadata

    result = {}
    for package in ("openvino", "nncf"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "missing"
    return result


def compress_model(
    model: ov.Model, precision: str, group_size: int, ratio: float
) -> tuple[ov.Model, str]:
    import nncf

    if precision == "fp16":
        return model, "fp16"
    mode = (
        nncf.CompressWeightsMode.INT8_ASYM
        if precision == "int8"
        else nncf.CompressWeightsMode.INT4_ASYM
    )
    # INT8 weight compression is per-channel in NNCF; only INT4 supports
    # group-wise quantization.
    kwargs = {"mode": mode, "group_size": -1 if precision == "int8" else group_size}
    if precision == "int4":
        kwargs["ratio"] = ratio
        with contextlib.suppress(AttributeError):
            kwargs["backup_precision"] = nncf.BackupPrecision.INT8_ASYM
    try:
        compressed = nncf.compress_weights(model, **kwargs)
        return compressed, precision
    except Exception:
        if precision == "int8":
            raise
        # Some submodels have no MatMul/Embedding layers suitable for INT4.
        # Fall back to INT8 rather than silently keeping fp32.
        kwargs["mode"] = nncf.CompressWeightsMode.INT8_ASYM
        kwargs.pop("ratio", None)
        kwargs.pop("backup_precision", None)
        compressed = nncf.compress_weights(model, **kwargs)
        return compressed, "int8-fallback"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ir-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--precision", choices=["fp16", "int8", "int4"], required=True)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--ratio", type=float, default=0.8)
    args = parser.parse_args(argv)

    source = Path(args.ir_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    for path in source.iterdir():
        if path.is_file() and path.suffix not in {".xml", ".bin"}:
            shutil.copy2(path, output / path.name)

    entries = []
    for xml_path in sorted(source.glob("*.xml")):
        bin_path = xml_path.with_suffix(".bin")
        out_xml = output / xml_path.name
        out_bin = output / bin_path.name
        entry = {"component": xml_path.stem, "requested": args.precision}
        try:
            model = ov.Core().read_model(str(xml_path))
            compressed, actual = compress_model(model, args.precision, args.group_size, args.ratio)
            ov.save_model(
                compressed,
                str(out_xml),
                compress_to_fp16=(args.precision == "fp16"),
            )
            entry.update({"actual": actual, "status": "ok"})
        except Exception as exc:
            shutil.copy2(xml_path, out_xml)
            if bin_path.is_file():
                shutil.copy2(bin_path, out_bin)
            entry.update({"actual": "source", "status": "copied", "error": str(exc)[:500]})
        entries.append(entry)
        print(f"{xml_path.name}: {entry['status']} -> {entry['actual']}")

    manifest = {
        "profile": f"ov-{args.precision}",
        "engine": "openvino",
        "precision": args.precision,
        "created_at": datetime.now(UTC).isoformat(),
        "versions": package_versions(),
        "components": entries,
        "files": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in sorted(output.iterdir())
            if path.is_file()
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"done: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
