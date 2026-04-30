from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cctv_cv.coco import COCO_CLASSES
from cctv_cv.domain import Detection


def letterbox(src_img: np.ndarray, target_size: tuple[int, int]) -> tuple[np.ndarray, float]:
    padded = np.ones((target_size[0], target_size[1], 3), dtype=np.float32) * 114.0
    ratio = min(target_size[0] / src_img.shape[0], target_size[1] / src_img.shape[1])
    resized = cv2.resize(
        src_img,
        (int(src_img.shape[1] * ratio), int(src_img.shape[0] * ratio)),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    return padded, ratio


@dataclass(slots=True)
class InferenceResult:
    detections: list[Detection]
    inference_ms: float


class YoloXDetector:
    def __init__(
        self,
        model_path: Path,
        detect_classes: list[str],
        confidence_threshold: float,
        nms_threshold: float,
        object_threshold: float,
    ) -> None:
        self.model_path = str(model_path)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.object_threshold = object_threshold
        self.input_size = (640, 640)
        self.strides = [8, 16, 32]
        self.net = cv2.dnn.readNet(self.model_path)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.default_labels = set(detect_classes)
        self.grids, self.expanded_strides = self._generate_anchors()

    def _generate_anchors(self) -> tuple[np.ndarray, np.ndarray]:
        grids = []
        expanded = []
        h_sizes = [self.input_size[0] // stride for stride in self.strides]
        w_sizes = [self.input_size[1] // stride for stride in self.strides]
        for h_size, w_size, stride in zip(h_sizes, w_sizes, self.strides):
            xv, yv = np.meshgrid(np.arange(h_size), np.arange(w_size))
            grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
            grids.append(grid)
            expanded.append(np.full((*grid.shape[:2], 1), stride))
        return np.concatenate(grids, axis=1), np.concatenate(expanded, axis=1)

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        padded, ratio = letterbox(rgb, self.input_size)
        blob = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :]
        return blob, ratio

    def _postprocess(
        self,
        outputs: np.ndarray,
        ratio: float,
        frame_shape: tuple[int, int, int],
        allowed_labels: set[str],
    ) -> list[Detection]:
        dets = outputs[0]
        dets[:, :2] = (dets[:, :2] + self.grids) * self.expanded_strides
        dets[:, 2:4] = np.exp(dets[:, 2:4]) * self.expanded_strides

        boxes = dets[:, :4]
        boxes_xywh = np.ones_like(boxes)
        boxes_xywh[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
        boxes_xywh[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
        boxes_xywh[:, 2] = boxes[:, 2]
        boxes_xywh[:, 3] = boxes[:, 3]

        scores = dets[:, 4:5] * dets[:, 5:]
        max_scores = np.amax(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        keep = cv2.dnn.NMSBoxesBatched(
            boxes_xywh.tolist(),
            max_scores.tolist(),
            class_ids.tolist(),
            self.confidence_threshold,
            self.nms_threshold,
        )
        if len(keep) == 0:
            return []

        kept = np.array(keep).reshape(-1)
        height, width = frame_shape[:2]
        detections: list[Detection] = []
        for index in kept:
            score = float(max_scores[index])
            if score < self.object_threshold:
                continue
            class_id = int(class_ids[index])
            label = COCO_CLASSES[class_id]
            if label not in allowed_labels:
                continue
            x0, y0, w_box, h_box = boxes_xywh[index] / ratio
            x1 = float(max(0.0, min(width, x0)))
            y1 = float(max(0.0, min(height, y0)))
            x2 = float(max(0.0, min(width, x0 + w_box)))
            y2 = float(max(0.0, min(height, y0 + h_box)))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    label=label,
                    score=score,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return detections

    def infer(self, frame: np.ndarray, allowed_labels: set[str] | None = None) -> InferenceResult:
        blob, ratio = self._preprocess(frame)
        start = time.perf_counter()
        self.net.setInput(blob)
        outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        inference_ms = (time.perf_counter() - start) * 1000.0
        labels = allowed_labels or self.default_labels
        detections = self._postprocess(outputs[0], ratio, frame.shape, labels)
        return InferenceResult(detections=detections, inference_ms=inference_ms)

    def close(self) -> None:
        return None

    def get_runtime_details(self) -> dict[str, object]:
        return {"backend": "opencv_dnn"}

    def close(self) -> None:
        return None
