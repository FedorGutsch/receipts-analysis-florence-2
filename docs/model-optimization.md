# Model optimization

## Why custom conversion

Florence-2 is not in the `optimum-intel` supported architecture list, so
`optimum-cli export openvino` is not the path. The official OpenVINO notebook
`notebooks/florence2` provides `ov_florence2_helper.py`, which converts the
checkpoint into four IR components:

1. image embedding;
2. text embedding;
3. encoder;
4. stateful decoder.

The helper is vendored under `scripts/vendor/` with Apache-2.0 attribution.

## Profiles

| Profile | Encoder | Decoder | Notes |
|---|---|---|---|
| `pytorch-fp32` | PyTorch FP32 | PyTorch FP32 | legacy baseline |
| `ov-fp32` | OpenVINO FP32 | OpenVINO FP32 | correctness baseline |
| `ov-fp16` | OpenVINO FP16 | OpenVINO FP16 | smaller, not always faster on CPU |
| `ov-int8` | NNCF INT8 | NNCF INT8 weight-only | main latency candidate |
| `ov-int4` | FP16/INT8 | NNCF INT4 weight-only | memory win, latency not guaranteed |

INT4 is weight-only in OpenVINO. Activations stay FP16/FP32 and the vision
encoder often remains FP16/INT8. Always report the actual per-component mix
from `manifest.json`; do not treat "int4" as a uniform model.

Pinned toolchain: `openvino==2025.4.1`, `nncf==2.19.0`, `torch==2.8.0`,
`torchvision==0.23.0`, `numpy==2.3.5`. OpenVINO 2026.5.1 produced degenerate
stateful-decoder output on the same IR during testing; do not bump the runtime
without re-running the `0001`/`0004` smoke and the CORD benchmark.

INT8 weight compression is per-channel in NNCF (`group_size=-1`); only INT4
uses group-wise compression. The manifest records copied submodels instead of
pretending every component was quantized.

## Quantization rules

- Calibration data must be receipt images from train/val, never the test split.
- INT8 weight-only is the safe first step; full PTQ requires a calibration
  dataset and may be sensitive to the stateful decoder.
- INT4 uses `group_size=128`, optional `ratio` for mixed INT4/INT8, and
  `backup_precision=int8_asym`.
- If a submodel has no supported layers, the quantizer copies it unchanged and
  records that in the manifest.

## Adaptive resize

Florence-2's processor always resizes its input to 768×768. "Adaptive resize"
therefore means a preprocessing/tiling policy:

- upscale very small receipts;
- downscale very large images with a long-side cap;
- choose tiled OCR for dense receipts;
- optionally escalate from full-frame to tiled when confidence is low.

Changing `processor.image_processor.crop_size` is a separate multi-resolution
IR experiment: the number of image tokens changes the encoder/cross-attention
shapes and the stateful decoder must be re-exported and validated.

## Benchmark interpretation

- ARM (Apple Silicon) results are `dev-smoke`; they are not production evidence.
- Final Pareto plots must come from `linux-x86_64`.
- Measure warm inference and cold start separately.
- Report p50/p95 latency, peak RSS, model size, core exact count, item F1 and
  field accuracy.
- Ten CORD images are a pilot. Quantization conclusions need a larger labeled
  test set.
