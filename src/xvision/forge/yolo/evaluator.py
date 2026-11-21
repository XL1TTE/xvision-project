from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from ultralytics import YOLO

from ...core.cancellation import CancellationToken, OperationCancelledException
from ...core.events import Event
from ...core.codec import (
    AppEvent,
    EvalStartEvent,
    EvalBatchEvent,
    EvalEndEvent,
)
from .metrics import calculate_ap_for_iou


@dataclass(frozen=True)
class SamplePolicy:
    """Throttle rules for detection sample streaming (presentation concern)."""
    max_samples: int = 8
    interval_sec: float = 0.5


@dataclass(frozen=True)
class DetectionSample:
    """One offered detection sample; the sink decides its wire shape."""
    image_path: Path
    frame_idx: int
    pred_boxes: list[list[float]]
    pred_scores: list[float]
    gt_boxes: list[list[float]]


class SampleStream:
    """Throttled sampler: evaluator offers every frame, sink receives a bounded stream.

    Owns the interval/count state so neither the evaluator nor the sink has to.
    """

    def __init__(self, sink, policy: SamplePolicy | None = None) -> None:
        self._sink = sink
        self._policy = policy or SamplePolicy()
        self._emitted = 0
        self._last_time = 0.0

    def offer(self, sample: DetectionSample) -> None:
        if self._emitted >= self._policy.max_samples:
            return
        now = time.monotonic()
        if now - self._last_time < self._policy.interval_sec:
            return
        self._last_time = now
        self._emitted += 1
        self._sink(sample)


@dataclass(frozen=True)
class EvaluationConfig:
    batch_size: int = 4
    confidence_threshold: float = 0.25


@dataclass(frozen=True)
class EvaluationMetrics:
    ap50: float
    ap75: float
    map50_95: float
    precision: float
    recall: float
    total_ground_truth: int
    total_predictions: int


ZERO_METRICS = EvaluationMetrics(
    ap50=0.0, ap75=0.0, map50_95=0.0, precision=0.0, recall=0.0,
    total_ground_truth=0, total_predictions=0,
)


class YoloEvaluator:
    """Evaluates a YOLO checkpoint against a bridge-produced dataset split.

    Uses ultralytics' own predictor for preprocessing correctness (letterbox),
    then scores with the model-agnostic greedy-matching AP from metrics.py.
    Cancellation mid-eval yields zeroed metrics with honest counts (old contract).
    """

    def __init__(
        self,
        events: Event[AppEvent],
        config: EvaluationConfig | None = None,
        device: str = "cpu",
        sampler: SampleStream | None = None,
    ) -> None:
        self._events = events
        self._config = config or EvaluationConfig()
        self._device = device
        self._sampler = sampler

    # --- data preparation ----------------------------------------------------------

    @staticmethod
    def _collect_split(dataset_root: Path, split: str) -> list[tuple[Path, Path]]:
        """(image_path, label_path) pairs of a bridge-produced split, dense frame order."""
        images_dir = dataset_root / "images" / split
        labels_dir = dataset_root / "labels" / split
        if not images_dir.is_dir():
            return []
        return [
            (image_path, labels_dir / f"{image_path.stem}.txt")
            for image_path in sorted(images_dir.glob("*.jpg"))
        ]

    @staticmethod
    def _load_ground_truth(label_path: Path, width: int, height: int) -> list[list[float]]:
        """YOLO label lines `0 cx cy w h` (normalized) -> corner boxes in pixels."""
        boxes: list[list[float]] = []
        if not label_path.is_file():
            return boxes
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, w, h = (float(p) for p in parts[1:5])
            boxes.append([
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            ])
        return boxes

    # --- evaluation ------------------------------------------------------------------

    def evaluate(
        self,
        weights_path: Path | str,
        dataset_root: Path,
        split: str = "val",
        cancellation_token: CancellationToken | None = None,
    ) -> EvaluationMetrics:
        from PIL import Image

        pairs = self._collect_split(dataset_root, split)
        batch_size = self._config.batch_size
        total_batches = (len(pairs) + batch_size - 1) // batch_size

        self._events.emit(
            EvalStartEvent(
                session_id="",
                total_samples=len(pairs),
                total_batches=total_batches,
                batch_size=batch_size,
                device=self._device,
                confidence_threshold=self._config.confidence_threshold,
            )
        )

        predictions: list[dict[str, torch.Tensor]] = []
        targets: list[dict[str, torch.Tensor]] = []
        total_predictions = 0
        total_ground_truth = 0
        started = time.monotonic()

        def emit_end(ap50: float, ap75: float, map50_95: float, precision: float, recall: float) -> None:
            self._events.emit(
                EvalEndEvent(
                    session_id="",
                    ap_50=ap50,
                    ap_75=ap75,
                    map_50_95=map50_95,
                    precision_50=precision,
                    recall_50=recall,
                    total_predictions=total_predictions,
                    total_ground_truths=total_ground_truth,
                    duration_sec=time.monotonic() - started,
                )
            )

        try:
            model = YOLO(str(weights_path))

            for batch_index in range(total_batches):
                if cancellation_token is not None:
                    cancellation_token.throw_if_cancellation_requested()

                chunk = pairs[batch_index * batch_size : (batch_index + 1) * batch_size]
                batch_started = time.monotonic()

                results = model.predict(
                    [str(p) for p, _ in chunk],
                    conf=self._config.confidence_threshold,
                    device=self._device,
                    verbose=False,
                )

                detections_found = 0
                for result, (image_path, label_path) in zip(results, chunk):
                    with Image.open(image_path) as img:
                        width, height = img.size

                    gt_boxes = self._load_ground_truth(label_path, width, height)
                    total_ground_truth += len(gt_boxes)

                    pred_boxes: list[list[float]] = []
                    pred_scores: list[float] = []
                    if result.boxes is not None:
                        pred_boxes = [list(map(float, box)) for box in result.boxes.xyxy.tolist()]
                        pred_scores = [float(c) for c in result.boxes.conf.tolist()]
                        detections_found += len(pred_boxes)
                    total_predictions += len(pred_boxes)

                    predictions.append({
                        "boxes": torch.tensor(pred_boxes, dtype=torch.float32).reshape(-1, 4),
                        "scores": torch.tensor(pred_scores, dtype=torch.float32).reshape(-1),
                    })
                    targets.append({
                        "boxes": torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4),
                    })

                    # Optional sample stream (throttling owned by SampleStream)
                    if self._sampler is not None:
                        self._sampler.offer(
                            DetectionSample(
                                image_path=image_path,
                                frame_idx=int(image_path.stem.split("_")[-1]),
                                pred_boxes=pred_boxes,
                                pred_scores=pred_scores,
                                gt_boxes=gt_boxes,
                            )
                        )

                self._events.emit(
                    EvalBatchEvent(
                        batch_index=batch_index,
                        total_batches=total_batches,
                        batch_size=batch_size,
                        duration_ms=(time.monotonic() - batch_started) * 1000.0,
                        detections_found=detections_found,
                    )
                )

        except OperationCancelledException:
            emit_end(0.0, 0.0, 0.0, 0.0, 0.0)
            return ZERO_METRICS

        ap50, precision50, recall50 = calculate_ap_for_iou(predictions, targets, 0.5)
        ap75, _, _ = calculate_ap_for_iou(predictions, targets, 0.75)
        map50_95 = sum(
            calculate_ap_for_iou(predictions, targets, 0.5 + 0.05 * i)[0]
            for i in range(10)
        ) / 10.0

        emit_end(ap50, ap75, map50_95, precision50, recall50)
        return EvaluationMetrics(
            ap50=ap50,
            ap75=ap75,
            map50_95=map50_95,
            precision=precision50,
            recall=recall50,
            total_ground_truth=total_ground_truth,
            total_predictions=total_predictions,
        )
