from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from cctv_cv.domain import Detection, TrackState


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    a_area = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1) * (by2 - by1))
    denom = a_area + b_area - inter_area
    if denom <= 0.0:
        return 0.0
    return inter_area / denom


@dataclass(slots=True)
class TrackerUpdate:
    active_tracks: list[TrackState]
    started_tracks: list[TrackState]
    ended_tracks: list[TrackState]


class MultiObjectTracker:
    def __init__(self, max_misses: int, min_iou: float, max_trail_points: int) -> None:
        self.max_misses = max_misses
        self.min_iou = min_iou
        self.max_trail_points = max_trail_points
        self.tracks: dict[int, TrackState] = {}
        self.next_track_id = 1

    def update(self, detections: list[Detection], now: float) -> TrackerUpdate:
        started: list[TrackState] = []
        ended: list[TrackState] = []
        unmatched_track_ids = set(self.tracks)
        unmatched_detection_ids = set(range(len(detections)))

        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self.tracks.items():
            for det_idx, detection in enumerate(detections):
                if detection.label != track.label:
                    continue
                overlap = iou(track.bbox, (detection.x1, detection.y1, detection.x2, detection.y2))
                if overlap >= self.min_iou:
                    candidates.append((overlap, track_id, det_idx))

        candidates.sort(reverse=True)
        for overlap, track_id, det_idx in candidates:
            if track_id not in unmatched_track_ids or det_idx not in unmatched_detection_ids:
                continue
            self._apply_detection(self.tracks[track_id], detections[det_idx], now)
            unmatched_track_ids.remove(track_id)
            unmatched_detection_ids.remove(det_idx)

        for det_idx in sorted(unmatched_detection_ids):
            track = self._create_track(detections[det_idx], now)
            self.tracks[track.track_id] = track
            started.append(track)

        for track_id in sorted(unmatched_track_ids):
            track = self.tracks[track_id]
            track.missed += 1
            if track.missed > self.max_misses:
                ended.append(track)
                del self.tracks[track_id]

        active = sorted(self.tracks.values(), key=lambda track: track.track_id)
        return TrackerUpdate(active_tracks=active, started_tracks=started, ended_tracks=ended)

    def _create_track(self, detection: Detection, now: float) -> TrackState:
        center = tuple(int(value) for value in detection.center)
        track = TrackState(
            track_id=self.next_track_id,
            label=detection.label,
            score=detection.score,
            bbox=(detection.x1, detection.y1, detection.x2, detection.y2),
            first_seen=now,
            last_seen=now,
            trail=deque([center], maxlen=self.max_trail_points),
            polygon=detection.polygon,
        )
        self.next_track_id += 1
        return track

    def _apply_detection(self, track: TrackState, detection: Detection, now: float) -> None:
        old_center = track.center
        new_center = detection.center
        dt = max(0.001, now - track.last_seen)
        step_distance = math.dist(old_center, new_center)
        track.distance_px += step_distance
        track.speed_px_s = step_distance / dt
        track.score = detection.score
        track.bbox = (detection.x1, detection.y1, detection.x2, detection.y2)
        track.polygon = detection.polygon
        track.hits += 1
        track.missed = 0
        track.last_seen = now
        track.trail.append(tuple(int(value) for value in new_center))
