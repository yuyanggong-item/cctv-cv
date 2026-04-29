from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import requests


@dataclass(slots=True)
class UploadOutcome:
    attempted: bool
    success: bool
    uploaded: list[str]
    message: str
    endpoint: str

    def as_dict(self) -> dict[str, object]:
        return {
            "attempted": self.attempted,
            "success": self.success,
            "uploaded": self.uploaded,
            "message": self.message,
            "endpoint": self.endpoint,
        }


class NvrUploader:
    def __init__(self, ip: str, stok: str, enabled: bool) -> None:
        self.ip = ip
        self.stok = stok
        self.enabled = enabled

    def upload_paths(self, paths: list[Path]) -> UploadOutcome:
        endpoint = ""
        if not self.enabled:
            return UploadOutcome(False, False, [], "NVR upload disabled", endpoint)
        if not self.stok:
            return UploadOutcome(False, False, [], "NVR upload requires CCTV_NVR_STOK", endpoint)
        if not self.ip:
            return UploadOutcome(False, False, [], "NVR IP is missing", endpoint)

        uploaded: list[str] = []
        session = requests.Session()
        for path in paths:
            filename = path.name
            endpoint = (
                f"http://{self.ip}/stok={quote(self.stok, safe='')}"
                f"/admin/system/upload_universal_file?filename={quote(filename)}&handler=multi_media"
            )
            with path.open("rb") as handle:
                response = session.post(endpoint, files={"file": (filename, handle)}, timeout=60)
            try:
                payload = response.json()
            except Exception:
                return UploadOutcome(True, False, uploaded, f"Non-JSON upload response for {filename}", endpoint)
            if response.ok and payload.get("error_code") == 0:
                uploaded.append(filename)
                continue
            return UploadOutcome(
                True,
                False,
                uploaded,
                f"Upload failed for {filename}: {payload}",
                endpoint,
            )
        return UploadOutcome(True, True, uploaded, "Upload completed", endpoint)
