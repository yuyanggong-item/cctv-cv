#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from cctv_cv.config import Settings
from cctv_cv.nvr_upload import NvrUploader


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description="Upload files to the TP-Link NVR multi-media store.")
    parser.add_argument("paths", nargs="+", help="Files to upload")
    parser.add_argument("--nvr-ip", default=settings.nvr_ip)
    parser.add_argument("--username", default=settings.nvr_username)
    parser.add_argument(
        "--password",
        default=settings.nvr_password,
        help="NVR password. Defaults to the env-backed CCTV_NVR_PASSWORD/TPLINK_NVR_PASSWORD value.",
    )
    parser.add_argument("--stok", default=settings.nvr_stok, help="Optional authenticated stok token from the NVR web session")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    uploader = NvrUploader(
        ip=args.nvr_ip,
        stok=args.stok,
        enabled=True,
        username=args.username,
        password=args.password,
    )
    paths = [Path(path).expanduser().resolve() for path in args.paths]
    outcome = uploader.upload_paths(paths)
    print(outcome.as_dict())
    return 0 if outcome.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
