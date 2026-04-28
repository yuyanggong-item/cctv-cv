from __future__ import annotations

import cv2
import numpy as np

from cctv_cv.domain import Detection


def extract_polygon(frame: np.ndarray, detection: Detection) -> tuple[tuple[int, int], ...]:
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, int(detection.x1)))
    y1 = max(0, min(height - 1, int(detection.y1)))
    x2 = max(0, min(width, int(detection.x2)))
    y2 = max(0, min(height, int(detection.y2)))

    box_width = x2 - x1
    box_height = y2 - y1
    if box_width < 20 or box_height < 20:
        return ()

    padding = max(6, int(min(box_width, box_height) * 0.12))
    crop_x1 = max(0, x1 - padding)
    crop_y1 = max(0, y1 - padding)
    crop_x2 = min(width, x2 + padding)
    crop_y2 = min(height, y2 + padding)
    roi = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if roi.size == 0:
        return ()

    rect_x = x1 - crop_x1
    rect_y = y1 - crop_y1
    rect_w = min(box_width, roi.shape[1] - rect_x - 1)
    rect_h = min(box_height, roi.shape[0] - rect_y - 1)
    if rect_w < 8 or rect_h < 8:
        return ()

    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)

    try:
        cv2.grabCut(
            roi,
            mask,
            (rect_x, rect_y, rect_w, rect_h),
            background_model,
            foreground_model,
            1,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return ()

    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ()

    contour = max(contours, key=cv2.contourArea)
    min_area = max(40.0, 0.08 * float(box_width * box_height))
    if cv2.contourArea(contour) < min_area:
        return ()

    epsilon = 0.01 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    points = []
    for point in approx.reshape(-1, 2):
        px = int(point[0]) + crop_x1
        py = int(point[1]) + crop_y1
        points.append((px, py))
    if len(points) < 3:
        return ()
    return tuple(points)
