# ARM benchmark smoke

Run: `20261211-120442-darwin-arm64`
Host: macOS 15.8, Apple M4, 16 GB, CPU-only
Purpose: `dev-smoke` — not final production evidence.

Dataset: 10 CORD test images (pilot). Metrics are counts, not statistically
significant percentages.

| Profile | Resize | Core exact | Item F1 | p50 s | Peak RSS MB | Model MB |
|---|---|---:|---:|---:|---:|---:|
| pytorch-fp32 | fixed | 9/10 | 0.900 | 13.695 | 1988 | 442 |
| pytorch-fp32 | adaptive | 6/10 | 0.733 | 13.376 | 2061 | 442 |
| ov-fp32 | fixed | 5/10 | 0.663 | 10.833 | 2972 | 1033 |
| ov-fp32 | adaptive | 5/10 | 0.813 | 13.907 | 2798 | 1033 |
| ov-fp16 | fixed | 5/10 | 0.663 | 9.683 | 1863 | 516 |
| ov-fp16 | adaptive | 5/10 | 0.813 | 12.657 | 1853 | 516 |
| ov-int8 | fixed | 4/10 | 0.616 | 10.777 | 2016 | 260 |
| ov-int8 | adaptive | 5/10 | 0.767 | 14.682 | 1961 | 260 |
| ov-int4 | fixed | 4/10 | 0.707 | 11.513 | 2054 | 194 |
| ov-int4 | adaptive | 6/10 | 0.750 | 15.121 | 1907 | 194 |

## What the graphs show

- `pareto_latency_accuracy.png` — latency vs core exact, bubble = peak RSS.
- `ram_accuracy.png` — RAM vs core exact, bubble = model size.
- `model_size.png` — IR size per profile.
- `resize_tradeoff.png` — fixed vs adaptive latency.

## Interpretation

- PyTorch fixed is the accuracy baseline (9/10, matching the legacy CORD
  pilot). Removing the extra resize before the legacy pipeline lifted PyTorch
  adaptive from 4/10 to 6/10; image `0004` is core-exact again.
- OpenVINO FP16 is the fastest OpenVINO profile here, but its accuracy remains
  lower than PyTorch on the same pipeline. This is a model/conversion gap, not
  a missing crop/tiling step.
- INT4 is the smallest artifact. It is not uniformly faster or more accurate;
  on this ARM host it is a memory/size trade-off.
- Adaptive resize is slower on every profile. CORD images are already framed,
  so crop/block escalation often adds cost without helping; it is still useful
  for photo-style inputs.
- The benchmark runs on ARM; final Pareto charts must be regenerated on
  `linux-x86_64` with the same scripts and a larger labeled test set.

Raw data: `metrics.json`, `summary.csv`, `report.html`.
