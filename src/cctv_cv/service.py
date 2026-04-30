from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import tempfile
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
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np

from cctv_cv.config import Settings
from cctv_cv.detectors import Detector, build_detector, resolve_detector_backend
from cctv_cv.domain import Detection, TrackState
from cctv_cv.event_store import EventStore
from cctv_cv.motion import MotionAnalysis, MotionBox, analyze_motion
from cctv_cv.nvr_upload import NvrUploader
from cctv_cv.segmentation import extract_polygon
from cctv_cv.tracker import MultiObjectTracker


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
    inference_fps: float = 0.0
    inference_ms: float = 0.0
    motion_ratio: float = 0.0
    motion_box_count: int = 0
    detection_count: int = 0
    last_frame_at: float = 0.0
    last_detection_at: float = 0.0
    motion_boxes_enabled: bool = True
    segmentation_enabled: bool = False
    active_tracks: list[dict[str, object]] = field(default_factory=list)


@dataclass(slots=True)
class EvidenceSession:
    track_id: int
    label: str
    dir_path: Path
    image_paths: list[str] = field(default_factory=list)
    local_image_paths: list[Path] = field(default_factory=list)
    last_saved_at: float = 0.0
    clip_path: str | None = None


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def ensure_model(model_path: Path, model_url: str) -> None:
    if model_path.exists() and model_path.stat().st_size > 0:
        return
    if not model_url:
        raise FileNotFoundError(
            f"Model '{model_path}' does not exist and CCTV_MODEL_URL is empty."
        )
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
        self.settings.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.store = EventStore(settings.db_path)
        self.tracker = MultiObjectTracker(
            max_misses=settings.max_track_misses,
            min_iou=settings.track_iou_threshold,
            max_trail_points=settings.max_trail_points,
        )
        self.nvr_uploader = NvrUploader(
            ip=settings.nvr_ip,
            stok=settings.nvr_stok,
            enabled=settings.nvr_upload_enabled,
        )
        self.detector: Detector | None = None
        self._state = RuntimeState(motion_boxes_enabled=settings.motion_boxes_enabled)
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._raw_lock = threading.Lock()
        self._tracker_lock = threading.Lock()
        self._latest_jpeg = self._encode_frame(render_placeholder("Starting detector service"))
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_at: float = 0.0
        self._latest_motion = MotionAnalysis(motion_ratio=0.0, gray_frame=np.zeros((1, 1), dtype=np.uint8), boxes=[])
        self._latest_tracks: list[TrackState] = []
        self._last_snapshot_at: dict[int, float] = {}
        self._evidence_sessions: dict[int, EvidenceSession] = {}
        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._last_inference_completed_at = 0.0

    def start(self) -> None:
        if self._capture_thread and self._capture_thread.is_alive():
            return
        self._prune_runtime_storage()
        self._stop_event.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="cctv-cv-capture", daemon=True)
        self._worker_thread = threading.Thread(target=self._worker_loop, name="cctv-cv-worker", daemon=True)
        self._capture_thread.start()
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        for thread in (self._capture_thread, self._worker_thread):
            if thread and thread.is_alive():
                thread.join(timeout=5)
        if self.detector is not None:
            self.detector.close()
            self.detector = None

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
                inference_fps=self._state.inference_fps,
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
        detector_backend = resolve_detector_backend(
            self.settings.model_backend,
            self.settings.model_path,
        )
        detector_details: dict[str, object] = {}
        if self.detector is not None:
            try:
                detector_details = self.detector.get_runtime_details()
            except Exception:
                detector_details = {}

        return {
            "source_state": snapshot.source_state,
            "model_state": snapshot.model_state,
            "last_error": snapshot.last_error,
            "frames_processed": snapshot.frames_processed,
            "fps": round(snapshot.fps, 2),
            "inference_fps": round(snapshot.inference_fps, 2),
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
            "detector_backend": detector_backend,
            "model_path": str(self.settings.model_path),
            "detector_runtime": detector_details,
            "detect_classes": self.settings.detect_classes,
            "segment_classes": self.settings.segment_classes,
            "confidence_threshold": self.settings.confidence_threshold,
            "object_threshold": self.settings.object_threshold,
            "motion_cell_size": self.settings.motion_cell_size,
            "motion_cell_min_ratio": round(self.settings.motion_cell_min_ratio, 4),
            "motion_binary_threshold": self.settings.motion_binary_threshold,
            "evidence_frame_interval_ms": self.settings.evidence_frame_interval_ms,
            "evidence_max_frames": self.settings.evidence_max_frames,
            "evidence_clip_fps": self.settings.evidence_clip_fps,
            "evidence_max_dirs": self.settings.evidence_max_dirs,
            "evidence_max_total_mb": self.settings.evidence_max_total_mb,
            "snapshot_max_files": self.settings.snapshot_max_files,
            "events_max_rows": self.settings.events_max_rows,
            "nvr_upload_enabled": self.settings.nvr_upload_enabled,
            "delete_local_after_nvr_upload": self.settings.delete_local_after_nvr_upload,
            "nvr_ip": self.settings.nvr_ip,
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

    def _set_state(self, **changes: object) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self._state, key, value)

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            capture = cv2.VideoCapture(self.settings.source_url, cv2.CAP_FFMPEG)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                message = "Could not open RTSP source. Retrying in 2 seconds."
                self._set_state(source_state="reconnecting", last_error=message)
                self._set_latest_frame(render_placeholder(message))
                time.sleep(2)
                continue

            previous_gray: np.ndarray | None = None
            next_preview_at = 0.0
            last_preview_perf = 0.0
            self._set_state(source_state="connected", last_error=None)

            while not self._stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    self._set_state(source_state="reconnecting", last_error="Frame read failed")
                    self._set_latest_frame(render_placeholder("Frame read failed. Reconnecting..."))
                    break

                frame = scale_frame(frame, self.settings.max_frame_width)
                now_wall = time.time()
                now_monotonic = time.monotonic()
                motion = analyze_motion(
                    frame=frame,
                    previous_gray=previous_gray,
                    cell_size=self.settings.motion_cell_size,
                    binary_threshold=self.settings.motion_binary_threshold,
                    min_cell_ratio=self.settings.motion_cell_min_ratio,
                    max_boxes=self.settings.motion_max_boxes,
                    emit_boxes=self.motion_boxes_enabled(),
                )
                previous_gray = motion.gray_frame

                with self._raw_lock:
                    self._latest_frame = frame.copy()
                    self._latest_frame_at = now_wall
                    self._latest_motion = motion

                if now_monotonic >= next_preview_at:
                    preview = self._render_frame(frame, self._snapshot_tracks(), motion.motion_ratio, motion.boxes)
                    self._set_latest_frame(preview)
                    next_preview_at = now_monotonic + (1.0 / max(1.0, self.settings.preview_fps))
                    preview_fps = self._state.fps
                    current_perf = time.perf_counter()
                    if last_preview_perf:
                        preview_fps = 1.0 / max(0.001, current_perf - last_preview_perf)
                    last_preview_perf = current_perf
                    self._set_state(fps=preview_fps)
                self._set_state(
                    source_state="connected",
                    motion_ratio=motion.motion_ratio,
                    motion_box_count=len(motion.boxes),
                    last_frame_at=now_wall,
                    active_tracks=[track.as_dict(now_wall) for track in self._snapshot_tracks()],
                )

            capture.release()
            time.sleep(1)

    def _worker_loop(self) -> None:
        try:
            self._set_state(model_state="downloading")
            ensure_model(self.settings.model_path, self.settings.model_url)
            self._set_state(model_state="loading")
            self.detector = build_detector(self.settings)
            self._set_state(model_state="ready", last_error=None)
        except Exception as exc:
            self._set_state(model_state="failed", last_error=str(exc))
            return

        next_detect_deadline = 0.0
        while not self._stop_event.is_set():
            frame, frame_at, motion = self._latest_frame_snapshot()
            if frame is None:
                time.sleep(0.05)
                continue

            active_tracks = self._snapshot_tracks()
            detect_interval = self.settings.active_detect_interval_ms / 1000.0
            active_mode = bool(active_tracks) or motion.motion_ratio >= self.settings.motion_threshold
            if not active_mode:
                detect_interval = self.settings.idle_detect_interval_ms / 1000.0

            now_monotonic = time.monotonic()
            if now_monotonic < next_detect_deadline:
                time.sleep(min(0.03, next_detect_deadline - now_monotonic))
                continue

            now_wall = time.time()
            inference_started_at = time.monotonic()
            allowed_labels = self.settings.active_class_set(self.segmentation_enabled())
            result = self.detector.infer(frame, allowed_labels=allowed_labels)
            detections = self._attach_segmentation(frame, result.detections)

            with self._tracker_lock:
                update = self.tracker.update(detections, now_wall)
                self._latest_tracks = [self._clone_track(track) for track in update.active_tracks]

            self._capture_active_evidence(frame, update.active_tracks)
            self._persist_track_events(frame, update.started_tracks, update.ended_tracks)

            end_monotonic = time.monotonic()
            inference_fps = 0.0
            if self._last_inference_completed_at:
                inference_fps = 1.0 / max(0.001, end_monotonic - self._last_inference_completed_at)
            self._last_inference_completed_at = end_monotonic
            inference_elapsed = end_monotonic - inference_started_at
            next_detect_deadline = end_monotonic + detect_interval
            if active_mode:
                next_detect_deadline = end_monotonic + max(0.0, detect_interval - inference_elapsed)

            self._set_state(
                model_state="ready",
                inference_ms=result.inference_ms,
                inference_fps=inference_fps,
                detection_count=len(detections),
                last_detection_at=now_wall,
                frames_processed=self._state.frames_processed + 1,
                active_tracks=[track.as_dict(now_wall) for track in self._snapshot_tracks()],
            )

    def _latest_frame_snapshot(self) -> tuple[np.ndarray | None, float, MotionAnalysis]:
        with self._raw_lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return frame, self._latest_frame_at, self._latest_motion

    def _snapshot_tracks(self) -> list[TrackState]:
        with self._tracker_lock:
            return [self._clone_track(track) for track in self._latest_tracks]

    def _clone_track(self, track: TrackState) -> TrackState:
        cloned = TrackState(
            track_id=track.track_id,
            label=track.label,
            score=track.score,
            bbox=track.bbox,
            first_seen=track.first_seen,
            last_seen=track.last_seen,
            hits=track.hits,
            missed=track.missed,
            speed_px_s=track.speed_px_s,
            distance_px=track.distance_px,
            polygon=tuple(track.polygon),
        )
        cloned.trail.extend(track.trail)
        return cloned

    def _drop_non_primary_tracks(self) -> None:
        allowed = self.settings.detect_class_set()
        with self._tracker_lock:
            for track_id, track in list(self.tracker.tracks.items()):
                if track.label not in allowed:
                    del self.tracker.tracks[track_id]
            self._latest_tracks = [self._clone_track(track) for track in self.tracker.tracks.values()]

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
            session = self._ensure_evidence_session(track)
            snapshot_path = self._save_evidence_frame(frame, track, session, "start", force=True)
            metadata = {
                "camera_ip": self.settings.camera_ip,
                "source": "direct-rtsp",
                "image_paths": list(session.image_paths),
                "clip_path": session.clip_path,
            }
            self.store.insert_event(
                "track_started",
                track,
                snapshot_path=snapshot_path,
                metadata=metadata,
            )
        for track in ended_tracks:
            if track.label not in primary_labels:
                continue
            session = self._evidence_sessions.pop(track.track_id, None)
            if session is None:
                session = self._ensure_evidence_session(track)
            end_path = self._save_evidence_frame(frame, track, session, "end", force=True)
            clip_path = self._build_evidence_clip(session)
            upload_result = self._maybe_upload_to_nvr(session)
            image_paths = list(session.image_paths)
            if upload_result.get("success") and upload_result.get("urls"):
                image_count = len(session.local_image_paths)
                uploaded_urls = list(upload_result["urls"])
                remote_clip = uploaded_urls[-1] if clip_path and uploaded_urls else None
                remote_images = uploaded_urls[:image_count]
                if remote_images:
                    image_paths = remote_images
                if remote_clip:
                    clip_path = remote_clip
                if self.settings.delete_local_after_nvr_upload:
                    shutil.rmtree(session.dir_path, ignore_errors=True)
            metadata = {
                "camera_ip": self.settings.camera_ip,
                "source": "direct-rtsp",
                "image_paths": image_paths,
                "clip_path": clip_path,
                "nvr_upload": upload_result,
            }
            self.store.insert_event(
                "track_ended",
                track,
                snapshot_path=end_path,
                metadata=metadata,
            )
            self._prune_runtime_storage()

    def _capture_active_evidence(self, frame: np.ndarray, tracks: list[TrackState]) -> None:
        primary_labels = self.settings.detect_class_set()
        for track in tracks:
            if track.label not in primary_labels:
                continue
            session = self._ensure_evidence_session(track)
            self._save_evidence_frame(frame, track, session, "live", force=False)

    def _ensure_evidence_session(self, track: TrackState) -> EvidenceSession:
        existing = self._evidence_sessions.get(track.track_id)
        if existing is not None:
            return existing
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_label = track.label.replace(" ", "_")
        path = self.settings.evidence_dir / f"{timestamp}_track_{track.track_id:04d}_{safe_label}"
        path.mkdir(parents=True, exist_ok=True)
        session = EvidenceSession(track_id=track.track_id, label=track.label, dir_path=path)
        self._evidence_sessions[track.track_id] = session
        return session

    def _save_evidence_frame(
        self,
        frame: np.ndarray,
        track: TrackState,
        session: EvidenceSession,
        phase: str,
        force: bool,
    ) -> str | None:
        now = time.time()
        if not force:
            if len(session.local_image_paths) >= self.settings.evidence_max_frames:
                return None
            if now - session.last_saved_at < self.settings.evidence_frame_interval_ms / 1000.0:
                return None

        index = len(session.local_image_paths) + 1
        filename = f"{index:04d}_{phase}.jpg"
        path = session.dir_path / filename
        annotated = self._render_frame(frame, [track], motion_ratio=0.0, motion_boxes=[], header=f"{phase} track={track.track_id}")
        cv2.imwrite(str(path), annotated)
        session.local_image_paths.append(path)
        url = self._artifact_url(path)
        session.image_paths.append(url)
        session.last_saved_at = now
        return url

    def _build_evidence_clip(self, session: EvidenceSession) -> str | None:
        if len(session.local_image_paths) < 2:
            return None
        first_frame = cv2.imread(str(session.local_image_paths[0]))
        if first_frame is None:
            return None
        clip_path = session.dir_path / "clip.mp4"
        manifest_dir = None
        try:
            manifest_dir = tempfile.TemporaryDirectory(prefix="cctv-clip-", dir=str(session.dir_path))
            sequence_dir = Path(manifest_dir.name)
            for index, image_path in enumerate(session.local_image_paths, start=1):
                target = sequence_dir / f"{index:04d}.jpg"
                target.symlink_to(image_path.resolve())
            command = [
                shutil.which("ffmpeg") or "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(max(1, self.settings.evidence_clip_fps)),
                "-i",
                str(sequence_dir / "%04d.jpg"),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "28",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(clip_path),
            ]
            subprocess.run(command, check=True)
        except Exception:
            return None
        finally:
            if manifest_dir is not None:
                manifest_dir.cleanup()
        session.clip_path = self._artifact_url(clip_path)
        return session.clip_path

    def _maybe_upload_to_nvr(self, session: EvidenceSession) -> dict[str, object]:
        candidate_paths: list[Path] = list(session.local_image_paths)
        clip_local = session.dir_path / "clip.mp4"
        if clip_local.exists():
            candidate_paths.append(clip_local)
        return self.nvr_uploader.upload_paths(candidate_paths).as_dict()

    def _prune_runtime_storage(self) -> None:
        self._prune_snapshot_dir()
        self._prune_evidence_dir()
        self.store.trim_recent(self.settings.events_max_rows)

    def _prune_snapshot_dir(self) -> None:
        files = sorted(
            [path for path in self.settings.snapshot_dir.glob("*.jpg") if path.is_file()],
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        stale = files[self.settings.snapshot_max_files :]
        self._upload_and_remove_files(stale)

    def _prune_evidence_dir(self) -> None:
        active_dirs = {session.dir_path for session in self._evidence_sessions.values()}
        evidence_dirs = [path for path in self.settings.evidence_dir.iterdir() if path.is_dir()]
        evidence_dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)

        for path in evidence_dirs[self.settings.evidence_max_dirs :]:
            if path not in active_dirs:
                self._upload_and_remove_dir(path)

        max_bytes = self.settings.evidence_max_total_mb * 1024 * 1024
        prunable = [path for path in self.settings.evidence_dir.iterdir() if path.is_dir() and path not in active_dirs]
        prunable.sort(key=lambda path: path.stat().st_mtime, reverse=True)

        def dir_size(directory: Path) -> int:
            total = 0
            for item in directory.rglob("*"):
                if item.is_file():
                    total += item.stat().st_size
            return total

        total_size = sum(dir_size(path) for path in self.settings.evidence_dir.iterdir() if path.is_dir())
        if total_size <= max_bytes:
            return

        for path in reversed(prunable):
            self._upload_and_remove_dir(path)
            total_size = sum(dir_size(directory) for directory in self.settings.evidence_dir.iterdir() if directory.is_dir())
            if total_size <= max_bytes:
                break

    def _upload_and_remove_files(self, paths: list[Path]) -> None:
        if not paths:
            return
        if self.settings.nvr_upload_enabled:
            outcome = self.nvr_uploader.upload_paths(paths)
            uploaded = set(outcome.uploaded)
            for path in paths:
                if path.name in uploaded:
                    path.unlink(missing_ok=True)
            return
        for path in paths:
            path.unlink(missing_ok=True)

    def _upload_and_remove_dir(self, path: Path) -> None:
        if not path.exists():
            return
        files = [item for item in sorted(path.rglob("*")) if item.is_file()]
        if not files:
            shutil.rmtree(path, ignore_errors=True)
            return
        if self.settings.nvr_upload_enabled:
            outcome = self.nvr_uploader.upload_paths(files)
            if outcome.success:
                shutil.rmtree(path, ignore_errors=True)
            return
        shutil.rmtree(path, ignore_errors=True)

    def _artifact_url(self, path: Path) -> str:
        return f"/artifacts/{path.relative_to(self.settings.runtime_dir).as_posix()}"

    def _attach_segmentation(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        if not detections or not self.segmentation_enabled():
            return detections
        enriched: list[Detection] = []
        for detection in detections[: self.settings.segment_max_detections]:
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
        if len(detections) > self.settings.segment_max_detections:
            enriched.extend(detections[self.settings.segment_max_detections :])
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
                cv2.rectangle(overlay, (motion_box.x1, motion_box.y1), (motion_box.x2, motion_box.y2), (70, 200, 255), -1)
                canvas = cv2.addWeighted(overlay, alpha * 0.28, canvas, 1.0 - alpha * 0.28, 0.0)
                cv2.rectangle(canvas, (motion_box.x1, motion_box.y1), (motion_box.x2, motion_box.y2), (70, 200, 255), 1)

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
            cv2.putText(canvas, label, (x1 + 4, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 24, 23), 2, cv2.LINE_AA)

        banner_height = 70
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], banner_height), (22, 27, 24), -1)
        primary = header or f"{self._state.source_state} | tracks={len(tracks)} | motion={motion_ratio:.3f} | cells={len(motion_boxes)}"
        secondary = (
            f"preview={self._state.fps:.1f}fps  infer={self._state.inference_fps:.2f}fps / {self._state.inference_ms:.0f}ms  "
            f"motion-boxes={'on' if motion_boxes_enabled else 'off'}  "
            f"segmentation={'on' if segmentation_enabled else 'off'}"
        )
        cv2.putText(canvas, primary, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (196, 226, 207), 2, cv2.LINE_AA)
        cv2.putText(canvas, secondary, (18, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (206, 214, 210), 1, cv2.LINE_AA)
        return canvas
