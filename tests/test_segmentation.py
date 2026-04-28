import cv2
import numpy as np

from cctv_cv.domain import Detection
from cctv_cv.segmentation import extract_polygon


def test_extract_polygon_finds_foreground_shape() -> None:
    frame = np.full((180, 180, 3), 20, dtype=np.uint8)
    cv2.rectangle(frame, (50, 40), (130, 150), (240, 240, 240), -1)
    detection = Detection(label="person", score=0.9, x1=45, y1=35, x2=135, y2=155)

    polygon = extract_polygon(frame, detection)

    assert len(polygon) >= 4
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    assert min(xs) <= 60
    assert max(xs) >= 120
    assert min(ys) <= 50
    assert max(ys) >= 140
