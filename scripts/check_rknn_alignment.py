#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def shell(cmd: str) -> str:
    result = subprocess.run(
        cmd,
        shell=True,
        check=True,
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        executable="/bin/bash",
    )
    return result.stdout.strip()


def main() -> int:
    site_version = shell(
        ".venv/bin/python - <<'PY'\n"
        "from pathlib import Path\n"
        "print(Path('.venv/lib/python3.11/site-packages/rknnlite/VERSION').read_text().strip())\n"
        "PY"
    )
    system_runtime_version = shell(
        "strings /usr/lib/aarch64-linux-gnu/librknnrt.so.2.2.0 | rg 'librknnrt version' -m 1 || true"
    )
    runtime_status = shell(
        ".venv/bin/python - <<'PY'\n"
        "from cctv_cv.config import Settings\n"
        "from cctv_cv.detectors import build_detector\n"
        "import cv2, json\n"
        "s = Settings.from_env()\n"
        "cap = cv2.VideoCapture(s.source_url, cv2.CAP_FFMPEG)\n"
        "cap.set(cv2.CAP_PROP_BUFFERSIZE,1)\n"
        "ok, frame = cap.read()\n"
        "cap.release()\n"
        "assert ok and frame is not None\n"
        "det = build_detector(s)\n"
        "res = det.infer(frame, allowed_labels=s.detect_class_set())\n"
        "payload = {\n"
        "  'backend': getattr(det, 'get_runtime_details', lambda: {})(),\n"
        "  'infer_ms': round(res.inference_ms, 2),\n"
        "  'detections': len(res.detections),\n"
        "}\n"
        "print('JSON_MARKER', json.dumps(payload))\n"
        "det.close()\n"
        "PY"
    )
    runtime_probe_line = ""
    for line in runtime_status.splitlines():
        if line.startswith("JSON_MARKER "):
            runtime_probe_line = line[len("JSON_MARKER ") :]
            break
    if not runtime_probe_line:
        raise RuntimeError("Failed to capture runtime probe JSON output.")

    report = {
        "python_rknn_version": site_version,
        "system_librknnrt": system_runtime_version,
        "runtime_probe": json.loads(runtime_probe_line),
        "notes": [
            "Current host system package line is 2.2.0.",
            "Project venv package line is 2.3.2.",
            "The service prefers RKNN/NPU by default on RK3588; CPU OpenCV is fallback only.",
        ],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
