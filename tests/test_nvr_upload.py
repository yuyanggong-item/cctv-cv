from pathlib import Path

from cctv_cv.nvr_upload import NvrUploader


def test_nvr_uploader_reports_disabled() -> None:
    uploader = NvrUploader(ip="192.168.1.240", stok="", enabled=False)
    result = uploader.upload_paths([Path("sample.jpg")])
    assert result.attempted is False
    assert result.success is False
    assert "disabled" in result.message.lower()


def test_nvr_uploader_requires_credentials() -> None:
    uploader = NvrUploader(ip="192.168.1.240", stok="", enabled=True, username="", password="")
    result = uploader.upload_paths([Path("sample.jpg")])
    assert result.attempted is False
    assert result.success is False
    assert "username and password" in result.message.lower()


def test_org_auth_pwd_matches_known_output() -> None:
    uploader = NvrUploader(ip="192.168.1.240", stok="", enabled=True, username="admin", password="jiruyi@5626")
    assert uploader._org_auth_pwd("jiruyi@5626") == "o2w7UPVu0AxfbwK"
