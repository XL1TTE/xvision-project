"""ONNX detector runtime: letterbox preprocessing + per-kind postprocessing.

Preprocessing convention: RGB, scaled to [0, 1], letterboxed to the graph's
declared square input size; boxes are mapped back to native frame coordinates.
Postprocessing dispatches on the validated output layout:
- nms_dets [1, N, 6]: rows [x1, y1, x2, y2, score, cls] letterboxed, NMS baked in;
  consumer filters by class and score, then inverse-letterboxes;
- yolo_raw [1, 4+nc, K]: cxcywh anchors with per-class scores; consumer decodes,
  applies NMS, then inverse-letterboxes.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .artifacts import DetectorContract


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # native-frame xyxy pixels
    score: float
    cls: int


@dataclass(frozen=True)
class LetterboxTransform:
    """Mapping between native frame coords and letterboxed network input."""

    scale: float
    pad_x: float
    pad_y: float
    frame_w: int
    frame_h: int

    @staticmethod
    def compute(frame_w: int, frame_h: int, net_size: int) -> "LetterboxTransform":
        if frame_w <= 0 or frame_h <= 0 or net_size <= 0:
            raise ValueError("frame dimensions and network size must be positive")
        scale = min(net_size / frame_w, net_size / frame_h)
        resized_w = int(round(frame_w * scale))
        resized_h = int(round(frame_h * scale))
        pad_x = (net_size - resized_w) / 2.0
        pad_y = (net_size - resized_h) / 2.0
        return LetterboxTransform(scale=scale, pad_x=pad_x, pad_y=pad_y, frame_w=frame_w, frame_h=frame_h)

    def to_native(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.pad_x) / self.scale, (y - self.pad_y) / self.scale)


def letterbox(frame_bgr: np.ndarray, net_size: int) -> np.ndarray:
    """BGR frame -> letterboxed float32 NCHW RGB tensor, scaled to [0, 1]."""
    h, w = frame_bgr.shape[:2]
    t = LetterboxTransform.compute(w, h, net_size)
    resized_w = int(round(w * t.scale))
    resized_h = int(round(h * t.scale))
    resized = cv2.resize(frame_bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((net_size, net_size, 3), 114, dtype=np.uint8)
    x0 = int(round(t.pad_x))
    y0 = int(round(t.pad_y))
    canvas[y0 : y0 + resized_h, x0 : x0 + resized_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw[np.newaxis, ...]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS via OpenCV (cv2.dnn.NMSBoxes), xywh-converted, score-descending output."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")
    if len(boxes) == 0:
        return []
    if boxes.ndim != 2 or boxes.shape[1] != 4 or scores.ndim != 1 or len(boxes) != len(scores):
        raise ValueError("boxes must have shape [N, 4] and scores shape [N]")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("boxes and scores must be finite")
    xywh = np.stack(
        [boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]],
        axis=1,
    ).tolist()
    indices = cv2.dnn.NMSBoxes(
        bboxes=xywh,
        scores=scores.tolist(),
        score_threshold=0.0,
        nms_threshold=float(iou_threshold),
    )
    order = sorted((int(i) for i in np.array(indices).flatten()), key=lambda i: -scores[i])
    return order


class Detector:
    """ORT-backed detector consuming a validated DetectorContract."""

    def __init__(self, contract: DetectorContract, score_threshold: float = 0.25, nms_iou: float = 0.45):
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be between 0 and 1")
        if not 0.0 <= nms_iou <= 1.0:
            raise ValueError("nms_iou must be between 0 and 1")
        self._contract = contract
        self._session = contract.session
        self._input_name = contract.input_name
        self._score_threshold = score_threshold
        self._nms_iou = nms_iou

    @property
    def contract(self) -> DetectorContract:
        return self._contract

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame must be a three-channel BGR image")
        if frame_bgr.dtype != np.uint8 or frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
            raise ValueError("frame must be a non-empty uint8 image")
        h, w = frame_bgr.shape[:2]
        net_input = letterbox(frame_bgr, self._contract.imgsz)
        outputs = self._session.run(None, {self._input_name: net_input})
        t = LetterboxTransform.compute(w, h, self._contract.imgsz)

        match self._contract.output_kind:
            case "nms_dets":
                return self._post_nms_dets(outputs[0], t)
            case "yolo_raw":
                return self._post_yolo_raw(outputs[0], t)
            case _:
                raise ValueError(f"unsupported output kind: {self._contract.output_kind}")

    def _post_nms_dets(self, raw: np.ndarray, t: LetterboxTransform) -> list[Detection]:
        """[1, N, 6] rows [x1, y1, x2, y2, score, cls], letterboxed coords, NMS baked."""
        rows = raw[0]
        person_cls = self._contract.person_class
        results: list[Detection] = []
        for x1, y1, x2, y2, score, cls in rows:
            if not np.isfinite([x1, y1, x2, y2, score, cls]).all():
                continue
            if float(score) < self._score_threshold:
                continue
            if int(cls) != person_cls:
                continue
            nx1, ny1 = t.to_native(float(x1), float(y1))
            nx2, ny2 = t.to_native(float(x2), float(y2))
            nx1, nx2 = np.clip([nx1, nx2], 0, t.frame_w)
            ny1, ny2 = np.clip([ny1, ny2], 0, t.frame_h)
            if nx2 <= nx1 or ny2 <= ny1:
                continue
            results.append(Detection(box=(nx1, ny1, nx2, ny2), score=float(score), cls=person_cls))
        return results

    def _post_yolo_raw(self, raw: np.ndarray, t: LetterboxTransform) -> list[Detection]:
        """[1, 4+nc, K]: cxcywh anchors + per-class scores. Decode + NMS here."""
        preds = raw[0]  # [4+nc, K]
        boxes_cxcywh = preds[:4, :]  # letterboxed coords
        class_scores = preds[4:, :]  # [nc, K]

        cls_ids = class_scores.argmax(axis=0)
        best_scores = class_scores.max(axis=0)

        person_cls = self._contract.person_class
        person_mask = cls_ids == person_cls
        conf_mask = (best_scores >= self._score_threshold) & np.isfinite(best_scores)
        mask = person_mask & conf_mask
        if not mask.any():
            return []

        idxs = np.flatnonzero(mask)
        cxcywh = boxes_cxcywh[:, idxs].T  # [M, 4]
        scores = best_scores[idxs]

        xyxy = np.empty_like(cxcywh)
        xyxy[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2.0
        xyxy[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2.0
        xyxy[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2.0
        xyxy[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2.0
        valid = np.isfinite(xyxy).all(axis=1) & (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
        xyxy, scores = xyxy[valid], scores[valid]
        if not len(xyxy):
            return []

        keep = nms(xyxy, scores, self._nms_iou)
        results: list[Detection] = []
        for i in keep:
            nx1, ny1 = t.to_native(float(xyxy[i, 0]), float(xyxy[i, 1]))
            nx2, ny2 = t.to_native(float(xyxy[i, 2]), float(xyxy[i, 3]))
            nx1, nx2 = np.clip([nx1, nx2], 0, t.frame_w)
            ny1, ny2 = np.clip([ny1, ny2], 0, t.frame_h)
            if nx2 <= nx1 or ny2 <= ny1:
                continue
            results.append(Detection(box=(nx1, ny1, nx2, ny2), score=float(scores[i]), cls=person_cls))
        return results
