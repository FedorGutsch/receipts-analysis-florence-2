from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from receipts.config import BASE_DIR, Settings
from receipts.domain.errors import OcrError
from receipts.domain.ports import OcrRequest, OcrResult
from receipts.infrastructure.ocr.resize import legacy_profile_for, prepare_image


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


class LegacyPyTorchEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.python = _resolve(settings.legacy_python)
        self.florence_python = _resolve(settings.florence_python)
        self.script = settings.legacy_python.parent.parent / "process_receipt.py"
        if not self.script.is_file():
            self.script = BASE_DIR / "legacy" / "process_receipt.py"

    def process(self, request: OcrRequest) -> OcrResult:
        if not self.python.is_file():
            raise OcrError(
                f"Legacy Python not found at {self.python}. Run `cd legacy && bash setup.sh`."
            )
        if not self.florence_python.is_file():
            raise OcrError(
                f"Florence Python not found at {self.florence_python}. Run `cd legacy && bash setup.sh`."
            )
        request.output_dir.mkdir(parents=True, exist_ok=True)
        working = request.output_dir / "input.png"
        decision = prepare_image(request.image_path, working, request.profile.resize_policy)
        profile = legacy_profile_for(request.profile.resize_policy)
        started = time.perf_counter()
        env = os.environ.copy()
        env["FLORENCE_PYTHON"] = str(self.florence_python)
        command = [
            str(self.python),
            str(self.script),
            "--image",
            str(working),
            "--profile",
            profile,
            "--output-dir",
            str(request.output_dir),
            "--max-new-tokens",
            str(request.max_new_tokens),
        ]
        completed = subprocess.run(
            command,
            cwd=BASE_DIR,
            env=env,
            capture_output=True,
            text=True,
            timeout=self.settings.ocr_timeout_s,
        )
        elapsed = time.perf_counter() - started
        if completed.returncode != 0:
            raise OcrError(
                "Legacy pipeline failed\n"
                f"stdout:\n{completed.stdout[-2000:]}\n"
                f"stderr:\n{completed.stderr[-4000:]}"
            )
        result_path = request.output_dir / "result.json"
        if not result_path.is_file():
            raise OcrError("Legacy pipeline produced no result.json")
        data = json.loads(result_path.read_text(encoding="utf-8"))
        payload = data.get("output")
        if not isinstance(payload, dict):
            raise OcrError("Legacy result.json has no output object")
        artifacts = {
            kind: path
            for kind, path in (data.get("artifacts") or {}).items()
            if isinstance(path, str) and Path(path).is_file()
        }
        return OcrResult(
            payload=payload,
            artifacts=artifacts,
            timings={**(data.get("timings") or {}), "wall_s": elapsed},
            engine="pytorch",
            precision="fp32",
            resize=decision.as_dict(),
            raw=data,
        )
