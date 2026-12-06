"""Shared frame resizing helpers."""
from __future__ import annotations

import cv2
import numpy as np


def resize_to_fit(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize without changing aspect ratio, letterboxing into a fixed canvas."""
    if width <= 0 or height <= 0:
        return frame
    source_h, source_w = frame.shape[:2]
    if source_h <= 0 or source_w <= 0:
        raise ValueError("cannot resize an empty frame")

    scale = min(width / source_w, height / source_h)
    resized_w = max(1, round(source_w * scale))
    resized_h = max(1, round(source_h * scale))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((height, width, 3), dtype=frame.dtype)
    x = (width - resized_w) // 2
    y = (height - resized_h) // 2
    canvas[y : y + resized_h, x : x + resized_w] = resized
    return canvas
