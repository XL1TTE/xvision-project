"""BoT-SORT tracking over detector outputs.

Geometry-only cascade + camera-motion compensation always run; appearance
association activates when a ReID embedder is supplied.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import supervision as sv  # noqa: E402
from trackers.core.botsort import BoTSORTTracker
from trackers.reid import ReIDConfig

from .detector import Detection
from .reid import Embedder


@dataclass(frozen=True)
class TrackedBox:
    track_id: int
    box: tuple[float, float, float, float]  # native-frame xyxy pixels
    score: float


class _OnnxReIDEncoder:
    """Adapts our ONNX Embedder to the trackers ReIDEncoder protocol."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    def extract_embeddings(self, detections: sv.Detections, frame: np.ndarray) -> np.ndarray:
        boxes = [tuple(map(float, box)) for box in detections.xyxy]
        return self._embedder.embed(frame, boxes)


class Tracker:
    """Per-stream tracker facade."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        reid_threshold: float = 0.5,
        track_activation_threshold: float = 0.7,
        high_conf_det_threshold: float = 0.6,
        max_lost_frames: int = 15,
        min_consecutive_frames: int = 2,
        frame_rate: float = 30.0,
        enable_cmc: bool = True,
    ) -> None:
        """See parameters on `BoTSORTTracker`; thresholds mirror BoT-SORT paper defaults."""
        reid_config = ReIDConfig(
            ema_alpha=0.8,
            appearance_threshold=0.5 * (1.0 - reid_threshold),
            proximity_threshold=0.5,
            fusion="botsort",
        )
        self._tracker = BoTSORTTracker(
            lost_track_buffer=max_lost_frames,
            frame_rate=frame_rate,
            track_activation_threshold=track_activation_threshold,
            minimum_consecutive_frames=min_consecutive_frames,
            high_conf_det_threshold=high_conf_det_threshold,
            enable_cmc=enable_cmc,
            reid_model=_OnnxReIDEncoder(embedder) if embedder is not None else None,
            reid_config=reid_config if embedder is not None else None,
        )
        self._reid_enabled = embedder is not None

    def update(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        timestamp: float | None = None,
    ) -> list[TrackedBox]:
        """Advances the tracker one frame; returns confirmed tracked boxes.

        `timestamp` is the frame time in seconds; pass None for fixed-rate mode.
        Detections with tracker_id == -1 (unconfirmed/anti-blink) are filtered out.
        """
        if len(detections) > 0:
            dets = sv.Detections(
                xyxy=np.array([d.box for d in detections], dtype=np.float32),
                confidence=np.array([d.score for d in detections], dtype=np.float32),
                class_id=np.array([d.cls for d in detections], dtype=np.int64),
            )
        else:
            dets = sv.Detections.empty()

        # ReID needs the frame on every update; geometry-only BoT-SORT ignores it
        frame = frame_bgr if self._reid_enabled else None
        tracked = self._tracker.update(dets, frame=frame, timestamp=timestamp)

        out: list[TrackedBox] = []
        for i in range(len(tracked)):
            track_id = int(tracked.tracker_id[i])
            if track_id < 0:
                continue
            score = float(tracked.confidence[i]) if tracked.confidence is not None else 0.0
            out.append(
                TrackedBox(
                    track_id=track_id,
                    box=tuple(map(float, tracked.xyxy[i])),
                    score=score,
                )
            )
        return out

    def reset(self) -> None:
        """Resets all tracks when switching videos/scenes."""
        self._tracker.reset()
