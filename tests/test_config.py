from pathlib import Path

from cctv_cv.config import Settings, build_rtsp_url, mask_secret_url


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


def test_active_class_set_adds_segment_classes_only_when_enabled() -> None:
    settings = Settings(
        repo_root=Path("."),
        tp_link_env_path=Path(".env"),
        source_url="",
        masked_source_url="",
        camera_ip="",
        server_host="",
        host="",
        port=18100,
        model_backend="rknn",
        model_path=Path("model.onnx"),
        model_url="",
        rknn_core_mask="0_1_2",
        rknn_input_format="nhwc",
        rknn_input_dtype="uint8",
        runtime_dir=Path("runtime"),
        snapshot_dir=Path("runtime/snapshots"),
        evidence_dir=Path("runtime/evidence"),
        db_path=Path("runtime/events.db"),
        preview_fps=8.0,
        detect_classes=["person", "car"],
        segment_classes=["chair", "book"],
        confidence_threshold=0.45,
        nms_threshold=0.45,
        object_threshold=0.45,
        segment_max_detections=12,
        active_detect_interval_ms=300,
        idle_detect_interval_ms=1200,
        motion_threshold=0.012,
        motion_boxes_enabled=True,
        motion_cell_size=48,
        motion_cell_min_ratio=0.08,
        motion_binary_threshold=18,
        motion_max_boxes=24,
        evidence_frame_interval_ms=700,
        evidence_max_frames=24,
        evidence_clip_fps=4,
        evidence_max_dirs=20,
        evidence_max_total_mb=1024,
        snapshot_max_files=120,
        events_max_rows=120,
        max_track_misses=8,
        track_iou_threshold=0.2,
        max_trail_points=32,
        max_frame_width=1280,
        jpeg_quality=82,
        snapshot_cooldown_seconds=12,
        nvr_ip="192.168.1.240",
        nvr_username="admin",
        nvr_password="secret",
        nvr_upload_enabled=False,
        delete_local_after_nvr_upload=True,
        nvr_stok="",
    )

    assert settings.active_class_set(False) == {"person", "car"}
    assert settings.active_class_set(True) == {"person", "car", "chair", "book"}
