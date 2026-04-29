import numpy as np

from cctv_cv.motion import analyze_motion


def test_analyze_motion_returns_cell_boxes_for_changed_regions() -> None:
    base = np.zeros((96, 96, 3), dtype=np.uint8)
    moved = base.copy()
    moved[24:48, 24:48] = 255

    first = analyze_motion(
        frame=base,
        previous_gray=None,
        cell_size=24,
        binary_threshold=10,
        min_cell_ratio=0.05,
        max_boxes=10,
        emit_boxes=True,
    )
    second = analyze_motion(
        frame=moved,
        previous_gray=first.gray_frame,
        cell_size=24,
        binary_threshold=10,
        min_cell_ratio=0.05,
        max_boxes=10,
        emit_boxes=True,
    )

    assert second.motion_ratio > 0
    assert len(second.boxes) >= 1
    assert any(box.x1 <= 24 <= box.x2 and box.y1 <= 24 <= box.y2 for box in second.boxes)
