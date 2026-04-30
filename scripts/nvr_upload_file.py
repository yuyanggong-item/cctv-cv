#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cctv_cv.nvr_upload import NvrUploader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload files to the TP-Link NVR multi-media store.")
    parser.add_argument("paths", nargs="+", help="Files to upload")
    parser.add_argument("--nvr-ip", default="192.168.1.240")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="", help="NVR password. If omitted, uploader only works with --stok.")
    parser.add_argument("--stok", default="", help="Optional authenticated stok token from the NVR web session")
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
