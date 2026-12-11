from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_ENGINES = ("pytorch", "openvino")
SUPPORTED_PRECISIONS = ("fp32", "fp16", "int8", "int4")
SUPPORTED_RESIZE_POLICIES = ("fixed", "adaptive")


@dataclass(frozen=True, slots=True)
class InferenceProfile:
    engine: str = "pytorch"
    precision: str = "fp32"
    resize_policy: str = "adaptive"

    def __post_init__(self) -> None:
        if self.engine not in SUPPORTED_ENGINES:
            raise ValueError(f"Unsupported engine: {self.engine}")
        if self.engine == "openvino" and self.precision not in SUPPORTED_PRECISIONS:
            raise ValueError(f"Unsupported precision: {self.precision}")
        if self.resize_policy not in SUPPORTED_RESIZE_POLICIES:
            raise ValueError(f"Unsupported resize policy: {self.resize_policy}")

    @property
    def key(self) -> str:
        if self.engine == "openvino":
            return f"ov-{self.precision}"
        return "pytorch-fp32"

    def as_dict(self) -> dict[str, str]:
        return {
            "engine": self.engine,
            "precision": self.precision,
            "resize_policy": self.resize_policy,
        }
