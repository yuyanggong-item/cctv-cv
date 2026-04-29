from pathlib import Path

from cctv_cv.nvr_upload import NvrUploader


def test_nvr_uploader_reports_disabled() -> None:
    uploader = NvrUploader(ip="192.168.1.240", stok="", enabled=False)
    result = uploader.upload_paths([Path("sample.jpg")])
    assert result.attempted is False
    assert result.success is False
    assert "disabled" in result.message.lower()


def test_nvr_uploader_requires_stok() -> None:
    uploader = NvrUploader(ip="192.168.1.240", stok="", enabled=True)
    result = uploader.upload_paths([Path("sample.jpg")])
    assert result.attempted is False
    assert result.success is False
    assert "stok" in result.message.lower()
