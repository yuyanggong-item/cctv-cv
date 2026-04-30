from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TPLINK_ENV_PATH = Path("/home/radxa/yuyang/test/tp-link/.env")
DEFAULT_MODEL_PATH = "models/yolox_s_i8.rknn"
DEFAULT_MODEL_BACKEND = "rknn"
DEFAULT_MODEL_URL = ""
DEFAULT_CONFIDENCE_THRESHOLD = 0.70
DEFAULT_OBJECT_THRESHOLD = 0.70
DEFAULT_DETECT_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
DEFAULT_SEGMENT_CLASSES = [
    "chair",
    "couch",
    "dining table",
    "laptop",
    "book",
    "cell phone",
    "mouse",
    "keyboard",
    "remote",
    "cup",
    "bottle",
]


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def mask_secret_url(url: str) -> str:
    if not url:
        return ""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    creds, host = parts.netloc.split("@", 1)
    if ":" not in creds:
        return url
    user = creds.split(":", 1)[0]
    return urlunsplit((parts.scheme, f"{user}:***@{host}", parts.path, parts.query, parts.fragment))


def build_rtsp_url(env: dict[str, str]) -> str:
    if env.get("CCTV_SOURCE_URL"):
        return env["CCTV_SOURCE_URL"]

    camera_ip = env.get("TPLINK_CAMERA_IP", "")
    username = env.get("TPLINK_CAMERA_USERNAME", "")
    password = env.get("TPLINK_CAMERA_PASSWORD", "")
    rtsp_path = env.get("TPLINK_CAMERA_RTSP_PATH", "stream1").lstrip("/")
    if not camera_ip or not username or not password:
        return ""

    safe_user = quote(username, safe="")
    safe_pass = quote(password, safe="")
    return f"rtsp://{safe_user}:{safe_pass}@{camera_ip}:554/{rtsp_path}"


def parse_csv(value: str, default: list[str]) -> list[str]:
    if not value:
        return default
    items = [item.strip() for item in value.split(",")]
    return [item for item in items if item]


def to_int(env: dict[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    return int(raw)


def to_float(env: dict[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    return float(raw)


def to_bool(env: dict[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    repo_root: Path
    tp_link_env_path: Path
    source_url: str
    masked_source_url: str
    camera_ip: str
    server_host: str
    host: str
    port: int
    model_backend: str
    model_path: Path
    model_url: str
    rknn_core_mask: str
    rknn_input_format: str
    rknn_input_dtype: str
    runtime_dir: Path
    snapshot_dir: Path
    evidence_dir: Path
    db_path: Path
    preview_fps: float
    detect_classes: list[str]
    segment_classes: list[str]
    confidence_threshold: float
    nms_threshold: float
    object_threshold: float
    segment_max_detections: int
    active_detect_interval_ms: int
    idle_detect_interval_ms: int
    motion_threshold: float
    motion_boxes_enabled: bool
    motion_cell_size: int
    motion_cell_min_ratio: float
    motion_binary_threshold: int
    motion_max_boxes: int
    evidence_frame_interval_ms: int
    evidence_max_frames: int
    evidence_clip_fps: int
    evidence_max_dirs: int
    evidence_max_total_mb: int
    snapshot_max_files: int
    events_max_rows: int
    max_track_misses: int
    track_iou_threshold: float
    max_trail_points: int
    max_frame_width: int
    jpeg_quality: int
    snapshot_cooldown_seconds: int
    nvr_ip: str
    nvr_username: str
    nvr_password: str
    nvr_upload_enabled: bool
    delete_local_after_nvr_upload: bool
    nvr_stok: str

    def detect_class_set(self) -> set[str]:
        return set(self.detect_classes)

    def segment_class_set(self) -> set[str]:
        return set(self.segment_classes)

    def active_class_set(self, segmentation_enabled: bool) -> set[str]:
        labels = self.detect_class_set()
        if segmentation_enabled:
            labels |= self.segment_class_set()
        return labels

    @classmethod
    def from_env(cls) -> "Settings":
        repo_env = load_env_file(REPO_ROOT / ".env")
        explicit_tp_link_env = (
            os.environ.get("TPLINK_ENV_PATH")
            or repo_env.get("TPLINK_ENV_PATH")
            or str(DEFAULT_TPLINK_ENV_PATH)
        )
        tp_link_env_path = Path(explicit_tp_link_env).expanduser()
        tp_link_env = load_env_file(tp_link_env_path)

        env: dict[str, str] = {}
        env.update(tp_link_env)
        env.update(repo_env)
        env.update(os.environ)

        runtime_dir = REPO_ROOT / "runtime"
        snapshot_dir = runtime_dir / "snapshots"
        evidence_dir = runtime_dir / "evidence"
        db_path = runtime_dir / "events.db"
        model_path = (REPO_ROOT / env.get("CCTV_MODEL_PATH", DEFAULT_MODEL_PATH)).resolve()

        source_url = build_rtsp_url(env)
        return cls(
            repo_root=REPO_ROOT,
            tp_link_env_path=tp_link_env_path,
            source_url=source_url,
            masked_source_url=mask_secret_url(source_url),
            camera_ip=env.get("TPLINK_CAMERA_IP", ""),
            server_host=env.get("TPLINK_LOCAL_HOST", ""),
            host=env.get("CCTV_HOST", "0.0.0.0"),
            port=to_int(env, "CCTV_PORT", 18100),
            model_backend=env.get("CCTV_MODEL_BACKEND", DEFAULT_MODEL_BACKEND).strip().lower(),
            model_path=model_path,
            model_url=env.get("CCTV_MODEL_URL", DEFAULT_MODEL_URL),
            rknn_core_mask=env.get("CCTV_RKNN_CORE_MASK", "0_1_2").strip().lower(),
            rknn_input_format=env.get("CCTV_RKNN_INPUT_FORMAT", "nhwc").strip().lower(),
            rknn_input_dtype=env.get("CCTV_RKNN_INPUT_DTYPE", "uint8").strip().lower(),
            runtime_dir=runtime_dir,
            snapshot_dir=snapshot_dir,
            evidence_dir=evidence_dir,
            db_path=db_path,
            preview_fps=to_float(env, "CCTV_PREVIEW_FPS", 8.0),
            detect_classes=parse_csv(
                env.get("CCTV_DETECT_CLASSES", ""),
                DEFAULT_DETECT_CLASSES,
            ),
            segment_classes=parse_csv(
                env.get("CCTV_SEGMENT_CLASSES", ""),
                DEFAULT_SEGMENT_CLASSES,
            ),
            confidence_threshold=to_float(env, "CCTV_CONFIDENCE", DEFAULT_CONFIDENCE_THRESHOLD),
            nms_threshold=to_float(env, "CCTV_NMS_THRESHOLD", 0.45),
            object_threshold=to_float(env, "CCTV_OBJECT_THRESHOLD", DEFAULT_OBJECT_THRESHOLD),
            segment_max_detections=to_int(env, "CCTV_SEGMENT_MAX_DETECTIONS", 12),
            active_detect_interval_ms=to_int(env, "CCTV_ACTIVE_DETECT_INTERVAL_MS", 300),
            idle_detect_interval_ms=to_int(env, "CCTV_IDLE_DETECT_INTERVAL_MS", 1200),
            motion_threshold=to_float(env, "CCTV_MOTION_THRESHOLD", 0.012),
            motion_boxes_enabled=to_bool(env, "CCTV_MOTION_BOXES_ENABLED", True),
            motion_cell_size=to_int(env, "CCTV_MOTION_CELL_SIZE", 48),
            motion_cell_min_ratio=to_float(env, "CCTV_MOTION_CELL_MIN_RATIO", 0.08),
            motion_binary_threshold=to_int(env, "CCTV_MOTION_BINARY_THRESHOLD", 18),
            motion_max_boxes=to_int(env, "CCTV_MOTION_MAX_BOXES", 24),
            evidence_frame_interval_ms=to_int(env, "CCTV_EVIDENCE_FRAME_INTERVAL_MS", 700),
            evidence_max_frames=to_int(env, "CCTV_EVIDENCE_MAX_FRAMES", 24),
            evidence_clip_fps=to_int(env, "CCTV_EVIDENCE_CLIP_FPS", 4),
            evidence_max_dirs=to_int(env, "CCTV_EVIDENCE_MAX_DIRS", 20),
            evidence_max_total_mb=to_int(env, "CCTV_EVIDENCE_MAX_TOTAL_MB", 1024),
            snapshot_max_files=to_int(env, "CCTV_SNAPSHOT_MAX_FILES", 120),
            events_max_rows=to_int(env, "CCTV_EVENTS_MAX_ROWS", 120),
            max_track_misses=to_int(env, "CCTV_MAX_TRACK_MISSES", 8),
            track_iou_threshold=to_float(env, "CCTV_TRACK_IOU_THRESHOLD", 0.2),
            max_trail_points=to_int(env, "CCTV_MAX_TRAIL_POINTS", 32),
            max_frame_width=to_int(env, "CCTV_MAX_FRAME_WIDTH", 1280),
            jpeg_quality=to_int(env, "CCTV_JPEG_QUALITY", 82),
            snapshot_cooldown_seconds=to_int(env, "CCTV_SNAPSHOT_COOLDOWN_SECONDS", 12),
            nvr_ip=env.get("CCTV_NVR_IP", env.get("TPLINK_NVR_IP", "")),
            nvr_username=env.get("CCTV_NVR_USERNAME", env.get("TPLINK_LOCAL_USERNAME", "")),
            nvr_password=env.get("CCTV_NVR_PASSWORD", env.get("TPLINK_NVR_PASSWORD", "")),
            nvr_upload_enabled=to_bool(env, "CCTV_NVR_UPLOAD_ENABLED", bool(env.get("TPLINK_NVR_PASSWORD"))),
            delete_local_after_nvr_upload=to_bool(env, "CCTV_DELETE_LOCAL_AFTER_NVR_UPLOAD", True),
            nvr_stok=env.get("CCTV_NVR_STOK", ""),
        )
