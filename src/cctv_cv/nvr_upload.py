from __future__ import annotations

import json
from base64 import b64decode, b64encode
from dataclasses import dataclass
import hashlib
from pathlib import Path
from urllib.parse import quote, unquote

import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import padding


@dataclass(slots=True)
class UploadOutcome:
    attempted: bool
    success: bool
    uploaded: list[str]
    urls: list[str]
    message: str
    endpoint: str

    def as_dict(self) -> dict[str, object]:
        return {
            "attempted": self.attempted,
            "success": self.success,
            "uploaded": self.uploaded,
            "urls": self.urls,
            "message": self.message,
            "endpoint": self.endpoint,
        }


class NvrUploader:
    def __init__(self, ip: str, stok: str, enabled: bool, username: str = "admin", password: str = "") -> None:
        self.ip = ip
        self.stok = stok
        self.enabled = enabled
        self.username = username
        self.password = password

    def upload_paths(self, paths: list[Path]) -> UploadOutcome:
        endpoint = ""
        if not self.enabled:
            return UploadOutcome(False, False, [], [], "NVR upload disabled", endpoint)
        if not self.ip:
            return UploadOutcome(False, False, [], [], "NVR IP is missing", endpoint)
        if not self.username or not self.password:
            return UploadOutcome(False, False, [], [], "NVR upload requires username and password", endpoint)

        uploaded: list[str] = []
        urls: list[str] = []
        session = requests.Session()
        stok = self.stok or self._login(session)
        if not stok:
            return UploadOutcome(True, False, uploaded, urls, "Failed to authenticate with NVR", endpoint)
        for path in paths:
            filename = path.name
            endpoint = (
                f"http://{self.ip}/stok={quote(stok, safe='')}"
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
                urls.append(f"http://{self.ip}/web-static/multimedia_files/{quote(filename)}")
                continue
            return UploadOutcome(
                True,
                False,
                uploaded,
                urls,
                f"Upload failed for {filename}: {payload}",
                endpoint,
            )
        return UploadOutcome(True, True, uploaded, urls, "Upload completed", endpoint)

    def _login(self, session: requests.Session) -> str:
        payload = {
            "method": "do",
            "login": {
                "password": self._org_auth_pwd(self.password),
                "username": self.username,
            },
        }
        response = session.post(
            f"http://{self.ip}/",
            headers={"Content-Type": "application/json;charset=UTF-8", "Accept": "application/json"},
            data=json.dumps(payload),
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        if data.get("error_code") == 0 and data.get("stok"):
            return str(data["stok"])

        challenge = data.get("data", {})
        if (
            data.get("error_code") != -40401
            or challenge.get("code") != -40401
            or "key" not in challenge
            or "nonce" not in challenge
        ):
            return ""

        encrypted = self._encrypt_login_password(
            password=self.password,
            key_b64=unquote(challenge["key"]),
            nonce=str(challenge["nonce"]),
        )
        login_payload = {
            "method": "do",
            "login": {
                "username": self.username,
                "password": encrypted,
                "passwdType": "md5",
                "encrypt_type": "3",
            },
        }
        login_response = session.post(
            f"http://{self.ip}/",
            headers={"Content-Type": "application/json;charset=UTF-8", "Accept": "application/json"},
            data=json.dumps(login_payload),
            timeout=15,
        )
        login_response.raise_for_status()
        login_data = login_response.json()
        return str(login_data.get("stok", ""))

    def _org_auth_pwd(self, password: str) -> str:
        key1 = "RDpbLfCPsJZ7fiv"
        key2 = (
            "yLwVl0zKqws7LgKPRQ84Mdt708T1qQ3Ha7xv3H7NyU84p21BriUWBU43odz3iP4rBL3cD02KZciXTysVXiV8ngg6vL48rPJy"
            "AUw0HurW20xqxv9aYb4M9wK1Ae0wlro510qXeU07kV57fQMc8L6aLgMLwygtc0F10a0Dg70TOoouyFhdysuRMO51yY5ZlOZZLE"
            "al1h0t9YQW0Ko7oBwmCAHoic4HYbUyVeU3sfQ1xtXcPcf1aT303wAQhv66qzW"
        )
        output = []
        for index in range(max(len(password), len(key1))):
            left = 187
            right = 187
            if index >= len(password):
                right = ord(key1[index])
            elif index >= len(key1):
                left = ord(password[index])
            else:
                left = ord(password[index])
                right = ord(key1[index])
            output.append(key2[(left ^ right) % len(key2)])
        return "".join(output)

    def _encrypt_login_password(self, password: str, key_b64: str, nonce: str) -> str:
        public_key = serialization.load_der_public_key(b64decode(key_b64))
        md5_password = hashlib.md5(("TPCQ75NF2Y:" + password).encode()).hexdigest().upper()
        payload = f"{md5_password}:{nonce}".encode()
        encrypted = public_key.encrypt(payload, padding.PKCS1v15())
        return b64encode(encrypted).decode()
