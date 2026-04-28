from cctv_cv.config import build_rtsp_url, mask_secret_url


def test_build_rtsp_url_from_tplink_env() -> None:
    url = build_rtsp_url(
        {
            "TPLINK_CAMERA_IP": "192.168.1.60",
            "TPLINK_CAMERA_USERNAME": "admin",
            "TPLINK_CAMERA_PASSWORD": "pa ss",
            "TPLINK_CAMERA_RTSP_PATH": "stream1",
        }
    )
    assert url == "rtsp://admin:pa%20ss@192.168.1.60:554/stream1"


def test_mask_secret_url_hides_password() -> None:
    masked = mask_secret_url("rtsp://admin:secret@192.168.1.60:554/stream1")
    assert masked == "rtsp://admin:***@192.168.1.60:554/stream1"
