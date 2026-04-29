from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from urllib.request import urlopen

# Prevent OpenCV/FFmpeg stream logs from blocking the service when stdout/stderr
# are attached to an interactive TTY or slow log sink.
os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")
os.environ.setdefault("OPENCV_VIDEOCAPTURE_DEBUG", "0")
os.environ.setdefault("OPENCV_FFMPEG_DEBUG", "0")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
os.environ.setdefault("OPENCV_FFMPEG_SKIP_LOG_CALLBACK", "0")
os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "1")

import cv2
import numpy as np

from cctv_cv.config import Settings
from cctv_cv.domain import Detection
from cctv_cv.domain import TrackState
from cctv_cv.event_store import EventStore
from cctv_cv.motion import MotionBox, analyze_motion
from cctv_cv.segmentation import extract_polygon
from cctv_cv.tracker import MultiObjectTracker
from cctv_cv.yolox import YoloXDetector


PALETTE = [
    (83, 193, 110),
    (73, 168, 240),
    (69, 210, 218),
    (110, 200, 255),
    (91, 103, 230),
    (69, 184, 132),
    (0, 170, 255),
]

if hasattr(cv2, "setNumThreads"):
    cv2.setNumThreads(1)


@dataclass(slots=True)
class RuntimeState:
    source_state: str = "booting"
    model_state: str = "booting"
    last_error: str | None = None
    frames_processed: int = 0
    fps: float = 0.0
    inference_ms: float = 0.0
    motion_ratio: float = 0.0
    motion_box_count: int = 0
    detection_count: int = 0
    last_frame_at: float = 0.0
    last_detection_at: float = 0.0
    motion_boxes_enabled: bool = True
    segmentation_enabled: bool = False
    active_tracks: list[dict[str, object]] = field(default_factory=list)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def ensure_model(model_path: Path, model_url: str) -> None:
    if model_path.exists() and model_path.stat().st_size > 0:
        return
    ensure_parent(model_path)
    with urlopen(model_url, timeout=120) as response, model_path.open("wb") as output:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            output.write(chunk)


def scale_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    ratio = max_width / float(width)
    return cv2.resize(frame, (int(width * ratio), int(height * ratio)), interpolation=cv2.INTER_AREA)

def track_color(track_id: int) -> tuple[int, int, int]:
    return PALETTE[(track_id - 1) % len(PALETTE)]


def render_placeholder(message: str, size: tuple[int, int] = (960, 540)) -> np.ndarray:
    width, height = size
    canvas = np.full((height, width, 3), (24, 28, 25), dtype=np.uint8)
    cv2.putText(canvas, "CCTV CV", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (170, 212, 188), 3)
    cv2.putText(canvas, message, (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 226, 222), 2)
    return canvas


class VisionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.store = EventStore(settings.db_path)
        self.tracker = MultiObjectTracker(
            max_misses=settings.max_track_misses,
            min_iou=settings.track_iou_threshold,
            max_trail_points=settings.max_trail_points,
        )
        self.detector: YoloXDetector | None = None
        self._state = RuntimeState(motion_boxes_enabled=settings.motion_boxes_enabled)
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest_jpeg = self._encode_frame(render_placeholder("Starting detector service"))
        self._last_snapshot_at: dict[int, float] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="cctv-cv-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)

    def recent_events(self, limit: int) -> list[dict[str, object]]:
        return self.store.recent_events(limit=limit)

    def frame_bytes(self) -> bytes:
        with self._frame_lock:
            return self._latest_jpeg

    def mjpeg_stream(self) -> Iterator[bytes]:
        while not self._stop_event.is_set():
            payload = self.frame_bytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-store\r\n\r\n" + payload + b"\r\n"
            )
            time.sleep(0.08)

    def status_payload(self) -> dict[str, object]:
        with self._lock:
            snapshot = RuntimeState(
                source_state=self._state.source_state,
                model_state=self._state.model_state,
                last_error=self._state.last_error,
                frames_processed=self._state.frames_processed,
                fps=self._state.fps,
                inference_ms=self._state.inference_ms,
                motion_ratio=self._state.motion_ratio,
                motion_box_count=self._state.motion_box_count,
                detection_count=self._state.detection_count,
                last_frame_at=self._state.last_frame_at,
                last_detection_at=self._state.last_detection_at,
                motion_boxes_enabled=self._state.motion_boxes_enabled,
                segmentation_enabled=self._state.segmentation_enabled,
                active_tracks=list(self._state.active_tracks),
            )
        return {
            "source_state": snapshot.source_state,
            "model_state": snapshot.model_state,
            "last_error": snapshot.last_error,
            "frames_processed": snapshot.frames_processed,
            "fps": round(snapshot.fps, 2),
            "inference_ms": round(snapshot.inference_ms, 2),
            "motion_ratio": round(snapshot.motion_ratio, 4),
            "motion_box_count": snapshot.motion_box_count,
            "detection_count": snapshot.detection_count,
            "last_frame_at": snapshot.last_frame_at,
            "last_detection_at": snapshot.last_detection_at,
            "motion_boxes_enabled": snapshot.motion_boxes_enabled,
            "segmentation_enabled": snapshot.segmentation_enabled,
            "active_tracks": snapshot.active_tracks,
            "camera_ip": self.settings.camera_ip,
            "server_host": self.settings.server_host,
            "source_url": self.settings.masked_source_url,
            "tp_link_env_path": str(self.settings.tp_link_env_path),
            "artifacts_path": str(self.settings.runtime_dir),
            "detect_classes": self.settings.detect_classes,
            "segment_classes": self.settings.segment_classes,
            "motion_cell_size": self.settings.motion_cell_size,
            "motion_cell_min_ratio": round(self.settings.motion_cell_min_ratio, 4),
            "motion_binary_threshold": self.settings.motion_binary_threshold,
        }

    def set_segmentation_enabled(self, enabled: bool) -> None:
        self._set_state(segmentation_enabled=enabled)
        if not enabled:
            self._drop_non_primary_tracks()

    def segmentation_enabled(self) -> bool:
        with self._lock:
            return self._state.segmentation_enabled

    def set_motion_boxes_enabled(self, enabled: bool) -> None:
        self._set_state(motion_boxes_enabled=enabled)

    def motion_boxes_enabled(self) -> bool:
        with self._lock:
            return self._state.motion_boxes_enabled

    def _drop_non_primary_tracks(self) -> None:
        allowed = self.settings.detect_class_set()
        for track_id, track in list(self.tracker.tracks.items()):
            if track.label not in allowed:
                del self.tracker.tracks[track_id]

    def _set_state(self, **changes: object) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self._state, key, value)

    def _run(self) -> None:
        try:
            self._set_state(source_state="booting", model_state="downloading")
            ensure_model(self.settings.model_path, self.settings.model_url)
            self.detector = YoloXDetector(
                model_path=self.settings.model_path,
                detect_classes=self.settings.detect_classes,
                confidence_threshold=self.settings.confidence_threshold,
                nms_threshold=self.settings.nms_threshold,
                object_threshold=self.settings.object_threshold,
            )
            self._set_state(model_state="ready", last_error=None)
        except Exception as exc:
            self._set_state(source_state="failed", model_state="failed", last_error=str(exc))
            self._set_latest_frame(render_placeholder(f"Model setup failed: {exc}"))
            return

        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

        while not self._stop_event.is_set():
            capture = cv2.VideoCapture(self.settings.source_url, cv2.CAP_FFMPEG)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                message = "Could not open RTSP source. Retrying in 2 seconds."
                self._set_state(source_state="reconnecting", last_error=message)
                self._set_latest_frame(render_placeholder(message))
                time.sleep(2)
                continue

            self._set_state(source_state="connected", last_error=None)
            previous_gray: np.ndarray | None = None
            last_detect_monotonic = 0.0
            last_loop = time.perf_counter()

            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    self._set_state(source_state="reconnecting", last_error="Frame read failed")
                    self._set_latest_frame(render_placeholder("Frame read failed. Reconnecting..."))
                    break

                now_wall = time.time()
                now_monotonic = time.monotonic()
                frame = scale_frame(frame, self.settings.max_frame_width)
                motion = analyze_motion(
                    frame=frame,
                    previous_gray=previous_gray,
                    cell_size=self.settings.motion_cell_size,
                    binary_threshold=self.settings.motion_binary_threshold,
                    min_cell_ratio=self.settings.motion_cell_min_ratio,
                    max_boxes=self.settings.motion_max_boxes,
                    emit_boxes=self.motion_boxes_enabled(),
                )
                motion_ratio = motion.motion_ratio
                previous_gray = motion.gray_frame

                has_active_tracks = bool(self.tracker.tracks)
                detect_interval = self.settings.active_detect_interval_ms / 1000.0
                if not has_active_tracks and motion_ratio < self.settings.motion_threshold:
                    detect_interval = self.settings.idle_detect_interval_ms / 1000.0

                inference_ms = self._state.inference_ms
                detection_count = self._state.detection_count
                if now_monotonic - last_detect_monotonic >= detect_interval:
                    allowed_labels = self.settings.active_class_set(self.segmentation_enabled())
                    result = self.detector.infer(frame, allowed_labels=allowed_labels)
                    detections = self._attach_segmentation(frame, result.detections)
                    update = self.tracker.update(detections, now_wall)
                    inference_ms = result.inference_ms
                    detection_count = len(detections)
                    last_detect_monotonic = now_monotonic
                    self._persist_track_events(frame, update.started_tracks, update.ended_tracks)
                    self._set_state(last_detection_at=now_wall)

                display = self._render_frame(
                    frame,
                    list(self.tracker.tracks.values()),
                    motion_ratio,
                    motion.boxes,
                )
                self._set_latest_frame(display)

                loop_seconds = max(0.001, time.perf_counter() - last_loop)
                last_loop = time.perf_counter()
                self._set_state(
                    source_state="connected",
                    frames_processed=self._state.frames_processed + 1,
                    fps=1.0 / loop_seconds,
                    inference_ms=inference_ms,
                    motion_ratio=motion_ratio,
                    motion_box_count=len(motion.boxes),
                    detection_count=detection_count,
                    last_frame_at=now_wall,
                    active_tracks=[track.as_dict(now_wall) for track in self.tracker.tracks.values()],
                )

            capture.release()
            time.sleep(1)

    def _persist_track_events(
        self,
        frame: np.ndarray,
        started_tracks: list[TrackState],
        ended_tracks: list[TrackState],
    ) -> None:
        primary_labels = self.settings.detect_class_set()
        for track in started_tracks:
            if track.label not in primary_labels:
                continue
            snapshot_path = self._save_snapshot(frame, track, "track_started")
            self.store.insert_event(
                "track_started",
                track,
                snapshot_path=snapshot_path,
                metadata={"camera_ip": self.settings.camera_ip, "source": "direct-rtsp"},
            )
        for track in ended_tracks:
            if track.label not in primary_labels:
                continue
            self.store.insert_event(
                "track_ended",
                track,
                snapshot_path=None,
                metadata={"camera_ip": self.settings.camera_ip, "source": "direct-rtsp"},
            )

    def _save_snapshot(self, frame: np.ndarray, track: TrackState, event_type: str) -> str | None:
        now = time.time()
        last_saved = self._last_snapshot_at.get(track.track_id, 0.0)
        if now - last_saved < self.settings.snapshot_cooldown_seconds:
            return None
        self._last_snapshot_at[track.track_id] = now
        annotated = self._render_frame(
            frame.copy(),
            [track],
            motion_ratio=0.0,
            motion_boxes=[],
            header=f"{event_type} track={track.track_id}",
        )
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        filename = f"{timestamp}_track_{track.track_id:04d}_{event_type}.jpg"
        path = self.settings.snapshot_dir / filename
        cv2.imwrite(str(path), annotated)
        return f"/artifacts/snapshots/{filename}"

    def _attach_segmentation(
        self,
        frame: np.ndarray,
        detections: list[Detection],
    ) -> list[Detection]:
        if not detections:
            return detections
        if not self.segmentation_enabled():
            return detections

        enriched: list[Detection] = []
        max_items = self.settings.segment_max_detections
        for detection in detections[:max_items]:
            polygon = extract_polygon(frame, detection)
            enriched.append(
                Detection(
                    label=detection.label,
                    score=detection.score,
                    x1=detection.x1,
                    y1=detection.y1,
                    x2=detection.x2,
                    y2=detection.y2,
                    polygon=polygon,
                )
            )
        if len(detections) > max_items:
            enriched.extend(detections[max_items:])
        return enriched

    def _encode_frame(self, frame: np.ndarray) -> bytes:
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.settings.jpeg_quality])
        if not ok:
            return b""
        return encoded.tobytes()

    def _set_latest_frame(self, frame: np.ndarray) -> None:
        payload = self._encode_frame(frame)
        with self._frame_lock:
            self._latest_jpeg = payload

    def _render_frame(
        self,
        frame: np.ndarray,
        tracks: list[TrackState],
        motion_ratio: float,
        motion_boxes: list[MotionBox],
        header: str | None = None,
    ) -> np.ndarray:
        canvas = frame.copy()
        segmentation_enabled = self.segmentation_enabled()
        motion_boxes_enabled = self.motion_boxes_enabled()
        if motion_boxes_enabled:
            for motion_box in motion_boxes:
                alpha = min(1.0, 0.15 + motion_box.changed_ratio * 0.75)
                overlay = canvas.copy()
                cv2.rectangle(
                    overlay,
                    (motion_box.x1, motion_box.y1),
                    (motion_box.x2, motion_box.y2),
                    (70, 200, 255),
                    -1,
                )
                canvas = cv2.addWeighted(overlay, alpha * 0.28, canvas, 1.0 - alpha * 0.28, 0.0)
                cv2.rectangle(
                    canvas,
                    (motion_box.x1, motion_box.y1),
                    (motion_box.x2, motion_box.y2),
                    (70, 200, 255),
                    1,
                )
        for track in tracks:
            color = track_color(track.track_id)
            x1, y1, x2, y2 = [int(value) for value in track.bbox]
            if segmentation_enabled and len(track.polygon) >= 3:
                polygon = np.array(track.polygon, dtype=np.int32).reshape(-1, 1, 2)
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [polygon], color)
                canvas = cv2.addWeighted(overlay, 0.2, canvas, 0.8, 0.0)
                cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
            trail = np.array(track.trail, dtype=np.int32)
            if len(trail) >= 2:
                cv2.polylines(canvas, [trail.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            center = tuple(int(value) for value in track.center)
            cv2.circle(canvas, center, 4, color, -1)
            mask_flag = " mask" if segmentation_enabled and track.polygon else ""
            label = f"{track.label} #{track.track_id} {track.speed_px_s:.0f}px/s{mask_flag}"
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
            cv2.rectangle(canvas, (x1, max(0, y1 - 24)), (x1 + text_size[0] + 10, y1), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (20, 24, 23),
                2,
                cv2.LINE_AA,
            )

        banner_height = 70
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], banner_height), (22, 27, 24), -1)
        primary = header or (
            f"{self._state.source_state} | tracks={len(tracks)} | motion={motion_ratio:.3f} | cells={len(motion_boxes)}"
        )
        secondary = (
            f"fps={self._state.fps:.1f}  infer={self._state.inference_ms:.1f}ms  "
            f"motion-boxes={'on' if motion_boxes_enabled else 'off'}  "
            f"segmentation={'on' if segmentation_enabled else 'off'}  "
            f"source={self.settings.camera_ip}  model={self.settings.model_path.name}"
        )
        cv2.putText(canvas, primary, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (196, 226, 207), 2, cv2.LINE_AA)
        cv2.putText(canvas, secondary, (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (206, 214, 210), 1, cv2.LINE_AA)
        return canvas
