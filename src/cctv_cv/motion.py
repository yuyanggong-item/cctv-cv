from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True, frozen=True)
class MotionBox:
    x1: int
    y1: int
    x2: int
    y2: int
    changed_ratio: float


@dataclass(slots=True)
class MotionAnalysis:
    motion_ratio: float
    gray_frame: np.ndarray
    boxes: list[MotionBox]


def analyze_motion(
    frame: np.ndarray,
    previous_gray: np.ndarray | None,
    cell_size: int,
    binary_threshold: int,
    min_cell_ratio: float,
    max_boxes: int,
    emit_boxes: bool,
) -> MotionAnalysis:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if previous_gray is None:
        return MotionAnalysis(motion_ratio=1.0, gray_frame=blurred, boxes=[])

    diff = cv2.absdiff(previous_gray, blurred)
    _, threshold = cv2.threshold(diff, binary_threshold, 255, cv2.THRESH_BINARY)
    threshold = cv2.dilate(threshold, None, iterations=1)
    motion_ratio = float(cv2.countNonZero(threshold)) / float(threshold.size)
    if not emit_boxes:
        return MotionAnalysis(motion_ratio=motion_ratio, gray_frame=blurred, boxes=[])

    boxes: list[MotionBox] = []
    height, width = threshold.shape
    step = max(8, cell_size)
    for y1 in range(0, height, step):
        y2 = min(height, y1 + step)
        for x1 in range(0, width, step):
            x2 = min(width, x1 + step)
            cell = threshold[y1:y2, x1:x2]
            if cell.size == 0:
                continue
            changed_ratio = float(cv2.countNonZero(cell)) / float(cell.size)
            if changed_ratio >= min_cell_ratio:
                boxes.append(MotionBox(x1=x1, y1=y1, x2=x2, y2=y2, changed_ratio=changed_ratio))

    boxes.sort(key=lambda item: item.changed_ratio, reverse=True)
    return MotionAnalysis(motion_ratio=motion_ratio, gray_frame=blurred, boxes=boxes[:max_boxes])
