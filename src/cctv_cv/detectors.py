from __future__ import annotations

from pathlib import Path
from typing import Protocol

from cctv_cv.config import Settings
from cctv_cv.yolox import InferenceResult, YoloXDetector


class Detector(Protocol):
    def infer(self, frame, allowed_labels: set[str] | None = None) -> InferenceResult:
        ...

    def close(self) -> None:
        ...

    def get_runtime_details(self) -> dict[str, object]:
        ...


def resolve_detector_backend(model_backend: str, model_path: Path) -> str:
    backend = model_backend.strip().lower() or "auto"
    if backend == "auto":
        return "rknn" if model_path.suffix.lower() == ".rknn" else "opencv_dnn"
    if backend in {"opencv_dnn", "rknn"}:
        return backend
    raise ValueError(
        f"Unsupported detector backend '{model_backend}'. Expected auto, opencv_dnn, or rknn."
    )


def build_detector(settings: Settings) -> Detector:
    backend = resolve_detector_backend(settings.model_backend, settings.model_path)
    if backend == "rknn":
        from cctv_cv.rknn_yolox import RknnYoloXDetector

        return RknnYoloXDetector(
            model_path=settings.model_path,
            detect_classes=settings.detect_classes,
            confidence_threshold=settings.confidence_threshold,
            nms_threshold=settings.nms_threshold,
            object_threshold=settings.object_threshold,
            core_mask=settings.rknn_core_mask,
            input_dtype=settings.rknn_input_dtype,
            input_format=settings.rknn_input_format,
        )

    return YoloXDetector(
        model_path=settings.model_path,
        detect_classes=settings.detect_classes,
        confidence_threshold=settings.confidence_threshold,
        nms_threshold=settings.nms_threshold,
        object_threshold=settings.object_threshold,
    )
