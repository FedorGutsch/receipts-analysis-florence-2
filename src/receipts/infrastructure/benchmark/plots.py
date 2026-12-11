from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PLOT_FILES = (
    "pareto_latency_accuracy.png",
    "ram_accuracy.png",
    "model_size.png",
    "resize_tradeoff.png",
)


def _label(row: dict[str, Any]) -> str:
    return f"{row['profile']}\n{row['resize_policy']}"


def _pareto(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: row["latency_p50_s"])
    frontier: list[dict[str, Any]] = []
    best = -1.0
    for row in ordered:
        if row["core_exact_rate"] > best:
            frontier.append(row)
            best = row["core_exact_rate"]
    return frontier


def render_all(rows: list[dict[str, Any]], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return []
    _pareto_plot(rows, out_dir / PLOT_FILES[0])
    _ram_plot(rows, out_dir / PLOT_FILES[1])
    _model_size_plot(rows, out_dir / PLOT_FILES[2])
    _resize_plot(rows, out_dir / PLOT_FILES[3])
    return list(PLOT_FILES)


def _pareto_plot(rows: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    sizes = [max(40, row.get("peak_rss_mb", 0) * 1.2) for row in rows]
    ax.scatter(
        [row["latency_p50_s"] for row in rows],
        [row["core_exact_rate"] for row in rows],
        s=sizes,
        alpha=0.75,
        c=[row.get("color_index", 0) for row in rows],
        cmap="viridis",
    )
    for row in rows:
        ax.annotate(_label(row), (row["latency_p50_s"], row["core_exact_rate"]), fontsize=7)
    frontier = _pareto(rows)
    if len(frontier) > 1:
        ax.plot(
            [row["latency_p50_s"] for row in frontier],
            [row["core_exact_rate"] for row in frontier],
            color="#245c4a",
            linestyle="--",
            linewidth=1.5,
            label="Pareto frontier",
        )
        ax.legend(loc="lower right")
    ax.set_xlabel("Latency p50, seconds")
    ax.set_ylabel("Core exact rate")
    ax.set_title("Latency / accuracy trade-off (bubble = peak RSS)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _ram_plot(rows: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        [row.get("peak_rss_mb", 0) for row in rows],
        [row["core_exact_rate"] for row in rows],
        s=[max(40, row.get("model_size_mb", 0) * 4) for row in rows],
        alpha=0.75,
        c=[row.get("color_index", 0) for row in rows],
        cmap="viridis",
    )
    for row in rows:
        ax.annotate(_label(row), (row.get("peak_rss_mb", 0), row["core_exact_rate"]), fontsize=7)
    ax.set_xlabel("Peak RSS, MB")
    ax.set_ylabel("Core exact rate")
    ax.set_title("RAM / accuracy trade-off (bubble = model size)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _model_size_plot(rows: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [_label(row) for row in rows]
    ax.bar(labels, [row.get("model_size_mb", 0) for row in rows], color="#2f6f59", alpha=0.85)
    ax.set_ylabel("Model size, MB")
    ax.set_title("Model artifact size by profile")
    ax.tick_params(axis="x", labelsize=7, rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _resize_plot(rows: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    profiles = sorted({row["profile"] for row in rows})
    policies = ["fixed", "adaptive"]
    for profile in profiles:
        selected = [row for row in rows if row["profile"] == profile]
        selected.sort(
            key=lambda row: (
                policies.index(row["resize_policy"]) if row["resize_policy"] in policies else 0
            )
        )
        if not selected:
            continue
        ax.plot(
            [
                policies.index(row["resize_policy"]) if row["resize_policy"] in policies else 0
                for row in selected
            ],
            [row["latency_p50_s"] for row in selected],
            marker="o",
            label=profile,
        )
    ax.set_xticks(range(len(policies)), policies)
    ax.set_ylabel("Latency p50, seconds")
    ax.set_title("Resize policy trade-off")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
