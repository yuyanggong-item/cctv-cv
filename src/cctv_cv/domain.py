from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class Detection:
    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    polygon: tuple[tuple[int, int], ...] = ()

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "score": round(self.score, 4),
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
            "segmented": bool(self.polygon),
        }


@dataclass(slots=True)
class TrackState:
    track_id: int
    label: str
    score: float
    bbox: tuple[float, float, float, float]
    first_seen: float
    last_seen: float
    hits: int = 1
    missed: int = 0
    speed_px_s: float = 0.0
    distance_px: float = 0.0
    trail: deque[tuple[int, int]] = field(default_factory=deque)
    polygon: tuple[tuple[int, int], ...] = ()

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    def as_dict(self, now: float | None = None) -> dict[str, object]:
        age_s = self.duration_s
        if now is not None:
            age_s = max(age_s, now - self.first_seen)
        x1, y1, x2, y2 = self.bbox
        return {
            "track_id": self.track_id,
            "label": self.label,
            "score": round(self.score, 4),
            "bbox": {
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
            },
            "speed_px_s": round(self.speed_px_s, 2),
            "distance_px": round(self.distance_px, 2),
            "age_s": round(age_s, 2),
            "hits": self.hits,
            "missed": self.missed,
            "trail": list(self.trail),
            "segmented": bool(self.polygon),
        }
