from pathlib import Path

import pytest

from cctv_cv.detectors import resolve_detector_backend


def test_resolve_detector_backend_prefers_rknn_for_rknn_suffix() -> None:
    assert resolve_detector_backend("auto", Path("model.rknn")) == "rknn"


def test_resolve_detector_backend_prefers_opencv_for_onnx_suffix() -> None:
    assert resolve_detector_backend("auto", Path("model.onnx")) == "opencv_dnn"


def test_resolve_detector_backend_accepts_explicit_backend() -> None:
    assert resolve_detector_backend("rknn", Path("model.onnx")) == "rknn"
    assert resolve_detector_backend("opencv_dnn", Path("model.rknn")) == "opencv_dnn"


def test_resolve_detector_backend_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError):
        resolve_detector_backend("cuda", Path("model.onnx"))
