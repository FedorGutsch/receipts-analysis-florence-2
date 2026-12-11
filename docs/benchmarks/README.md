# ARM benchmark smoke

Run: `20261211-085226-darwin-arm64`
Host: macOS 15.8, Apple M4, 16 GB, CPU-only
Purpose: `dev-smoke` — not final production evidence.

Dataset: 10 CORD test images (pilot). Metrics are counts, not statistically
significant percentages.

| Profile | Resize | Core exact | Item F1 | p50 s | Peak RSS MB | Model MB |
|---|---|---:|---:|---:|---:|---:|
| pytorch-fp32 | fixed | 9/10 | 0.900 | 13.233 | 1998 | 442 |
| pytorch-fp32 | adaptive | 4/10 | 0.717 | 15.119 | 1901 | 442 |
| ov-fp32 | fixed | 5/10 | 0.663 | 9.765 | 2901 | 1033 |
| ov-fp32 | adaptive | 4/10 | 0.717 | 12.952 | 2888 | 1033 |
| ov-fp16 | fixed | 5/10 | 0.663 | 8.335 | 1881 | 517 |
| ov-fp16 | adaptive | 4/10 | 0.717 | 11.840 | 1911 | 517 |
| ov-int8 | fixed | 4/10 | 0.616 | 11.135 | 2125 | 260 |
| ov-int8 | adaptive | 4/10 | 0.630 | 13.966 | 1998 | 260 |
| ov-int4 | fixed | 4/10 | 0.707 | 10.821 | 2149 | 194 |
| ov-int4 | adaptive | 5/10 | 0.790 | 15.556 | 2077 | 194 |

## What the graphs show

- `pareto_latency_accuracy.png` — latency vs core exact, bubble = peak RSS.
- `ram_accuracy.png` — RAM vs core exact, bubble = model size.
- `model_size.png` — IR size per profile.
- `resize_tradeoff.png` — fixed vs adaptive latency.

## Interpretation

- PyTorch fixed is the accuracy baseline (9/10, matching the legacy CORD
  pilot). OpenVINO FP16 is the fastest OpenVINO profile here, but its accuracy
  is lower on the same pipeline; the gap needs investigation before using it
  as the default.
- INT4 is the smallest artifact, but it is not uniformly faster or more
  accurate. On this ARM host it is a memory/size trade-off, not a clear win.
- Adaptive resize is slower on every profile. CORD images are already framed,
  so crop/block escalation often adds cost without helping; it is still
  useful for photo-style inputs and must be evaluated on a mixed dataset.
- The benchmark runs on ARM; final Pareto charts must be regenerated on
  `linux-x86_64` with the same scripts and a larger labeled test set.

Raw data: `metrics.json`, `summary.csv`, `report.html`.
