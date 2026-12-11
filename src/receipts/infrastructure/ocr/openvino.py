from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from receipts.config import BASE_DIR, Settings
from receipts.domain.errors import OcrError
from receipts.domain.ports import OcrRequest, OcrResult
from receipts.infrastructure.ocr.resize import prepare_image


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


class OpenVINOEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.python = _resolve(settings.openvino_python)
        self.model_root = _resolve(settings.openvino_model_dir)
        self.script = BASE_DIR / "scripts" / "openvino_pipeline.py"

    def process(self, request: OcrRequest) -> OcrResult:
        self.model_dir = self.model_root / request.profile.precision
        if not self.python.is_file():
            raise OcrError(
                f"OpenVINO Python not found at {self.python}. Create `.venv_openvino` first."
            )
        if not (self.model_dir / "encoder.xml").is_file():
            raise OcrError(f"OpenVINO IR not found at {self.model_dir}. Run `make models` first.")
        request.output_dir.mkdir(parents=True, exist_ok=True)
        working = request.output_dir / "input.png"
        decision = prepare_image(request.image_path, working, request.profile.resize_policy)
        started = time.perf_counter()
        command = [
            str(self.python),
            str(self.script),
            "--image",
            str(working),
            "--output-dir",
            str(request.output_dir),
            "--model-dir",
            str(self.model_dir),
            "--resize-policy",
            request.profile.resize_policy,
            "--block-repair",
            "always" if request.profile.resize_policy == "adaptive" else "off",
            "--max-new-tokens",
            str(request.max_new_tokens),
        ]
        completed = subprocess.run(
            command,
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=self.settings.ocr_timeout_s,
        )
        elapsed = time.perf_counter() - started
        if completed.returncode != 0:
            raise OcrError(
                "OpenVINO pipeline failed\n"
                f"stdout:\n{completed.stdout[-2000:]}\n"
                f"stderr:\n{completed.stderr[-4000:]}"
            )
        result_path = request.output_dir / "result.json"
        if not result_path.is_file():
            raise OcrError("OpenVINO pipeline produced no result.json")
        data = json.loads(result_path.read_text(encoding="utf-8"))
        payload = data.get("output")
        if not isinstance(payload, dict):
            raise OcrError("OpenVINO result.json has no output object")
        artifacts = {
            kind: path
            for kind, path in (data.get("artifacts") or {}).items()
            if isinstance(path, str) and Path(path).is_file()
        }
        return OcrResult(
            payload=payload,
            artifacts=artifacts,
            timings={**(data.get("timings") or {}), "wall_s": elapsed},
            engine="openvino",
            precision=request.profile.precision,
            resize=decision.as_dict(),
            raw=data,
        )
