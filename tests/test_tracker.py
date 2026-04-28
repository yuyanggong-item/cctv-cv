from cctv_cv.domain import Detection
from cctv_cv.tracker import MultiObjectTracker


def test_tracker_starts_updates_and_ends_tracks() -> None:
    tracker = MultiObjectTracker(max_misses=1, min_iou=0.1, max_trail_points=8)

    first = tracker.update(
        [Detection(label="person", score=0.8, x1=10, y1=10, x2=50, y2=80, polygon=((10, 10), (50, 10), (50, 80)))],
        now=100.0,
    )
    assert len(first.started_tracks) == 1
    assert first.active_tracks[0].track_id == 1
    assert first.active_tracks[0].polygon

    second = tracker.update(
        [Detection(label="person", score=0.82, x1=14, y1=12, x2=54, y2=82, polygon=((14, 12), (54, 12), (54, 82)))],
        now=101.0,
    )
    assert len(second.started_tracks) == 0
    assert second.active_tracks[0].track_id == 1
    assert second.active_tracks[0].hits == 2
    assert second.active_tracks[0].speed_px_s > 0
    assert second.active_tracks[0].polygon == ((14, 12), (54, 12), (54, 82))

    third = tracker.update([], now=102.0)
    assert len(third.ended_tracks) == 0
    assert third.active_tracks[0].missed == 1

    fourth = tracker.update([], now=103.0)
    assert len(fourth.active_tracks) == 0
    assert len(fourth.ended_tracks) == 1
    assert fourth.ended_tracks[0].track_id == 1
