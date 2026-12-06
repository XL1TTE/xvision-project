"""ReID embedder runtime: crop preprocessing + batched ONNX embedding extraction.

Convention for all embedders (validated at intake): crops resized to the
graph's declared H×W, scaled to [0, 1], ImageNet mean/std normalization;
outputs L2-normalized so dot product equals cosine similarity.
"""
from __future__ import annotations

import cv2
import numpy as np

from .artifacts import EmbedderContract

# ImageNet channel statistics applied after 0-1 scaling
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MIN_CROP_PIXELS = 10  # clamped minimum crop side (old demo contract)


class Embedder:
    """ORT-backed embedding extractor consuming a validated EmbedderContract."""

    def __init__(self, contract: EmbedderContract, batch_size: int = 32):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._contract = contract
        self._session = contract.session
        self._input_name = contract.input_name
        self._batch_size = batch_size

    @property
    def contract(self) -> EmbedderContract:
        return self._contract

    def embed(self, frame_bgr: np.ndarray, boxes_xyxy: list[tuple[float, float, float, float]]) -> np.ndarray:
        """Extracts L2-normalized embeddings for person crops.

        Returns [M, dim]; empty array when no valid crops.
        """
        if not boxes_xyxy:
            return np.zeros((0, self._contract.embedding_dim), dtype=np.float32)

        # Preserve one output row per input box; tracker ReID encoders require
        # positional alignment with detections, including invalid/empty crops.
        result = np.zeros((len(boxes_xyxy), self._contract.embedding_dim), dtype=np.float32)
        valid: list[tuple[int, np.ndarray]] = []
        for index, box in enumerate(boxes_xyxy):
            crop = self._crop(frame_bgr, box)
            if crop is not None:
                valid.append((index, crop))

        for start in range(0, len(valid), self._batch_size):
            batch = valid[start : start + self._batch_size]
            embeddings = self._embed_batch([crop for _, crop in batch])
            for row, (index, _) in enumerate(batch):
                result[index] = embeddings[row]
        return result

    def _crop(self, frame_bgr: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        x1 = int(max(0, min(box[0], w - 1)))
        y1 = int(max(0, min(box[1], h - 1)))
        x2 = int(max(x1 + 1, min(box[2], w)))
        y2 = int(max(y1 + 1, min(box[3], h)))
        if x2 - x1 < _MIN_CROP_PIXELS or y2 - y1 < _MIN_CROP_PIXELS:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        h, w = self._contract.height, self._contract.width
        resized = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        normalized = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        chw = normalized.transpose(2, 0, 1)
        return chw[np.newaxis, ...]

    def _embed_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        feed = np.concatenate([self._preprocess(c) for c in crops], axis=0)
        outputs = self._session.run(None, {self._input_name: feed})
        embeddings = outputs[0].astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
        return embeddings / norms
