from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageOps

MAX_LONG_SIDE = 4096
ADAPTIVE_SHORT_SIDE = 1024


@dataclass(frozen=True, slots=True)
class ResizeDecision:
    policy: str
    source_width: int
    source_height: int
    output_width: int
    output_height: int
    scale: float
    note: str

    def as_dict(self) -> dict:
        return asdict(self)


def prepare_image(source: Path, destination: Path, policy: str) -> ResizeDecision:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
        width, height = image.size
        scale = 1.0
        note = "fixed"
        if policy == "adaptive":
            short = min(width, height)
            long = max(width, height)
            if short < 900:
                scale = min(2.0, ADAPTIVE_SHORT_SIDE / max(1, short))
                note = "upscaled small receipt"
            elif short > 1600:
                scale = max(0.5, 1400 / short)
                note = "downscaled large receipt"
            else:
                note = "size already suitable"
            if long * scale > MAX_LONG_SIDE:
                scale = MAX_LONG_SIDE / long
                note = "capped max long side"
        output_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        if output_size != image.size:
            image = image.resize(output_size, Image.Resampling.LANCZOS)
        image.save(destination)
    return ResizeDecision(
        policy=policy,
        source_width=width,
        source_height=height,
        output_width=output_size[0],
        output_height=output_size[1],
        scale=round(scale, 4),
        note=note,
    )


def legacy_profile_for(policy: str) -> str:
    return "photo" if policy == "adaptive" else "cord"
