"""Local video file reader: capture thread publishing the latest frame.

Static videos loop back to the start on EOF; the reader always keeps only the
most recent frame (latest-value semantics for the inference worker).
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
from .frames import resize_to_fit


class LocalVideoReader:
    def __init__(
        self,
        video_path: str,
        target_width: int = 960,
        target_height: int = 540,
        status_callback: Optional[Callable[[str, str], None]] = None,
        frame_callback: Optional[Callable[[int], None]] = None,
    ):
        self.video_path = video_path
        self.target_width = target_width
        self.target_height = target_height
        self.status_callback = status_callback
        self.frame_callback = frame_callback
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._fps = 30.0
        self._thread: Optional[threading.Thread] = None

    def _notify(self, stage: str, message: str) -> None:
        if self.status_callback:
            try:
                self.status_callback(stage, message)
            except Exception:
                pass

    def start(self) -> None:
        self._notify("BUFFERING", "Opening local video file...")
        self._cap = cv2.VideoCapture(self.video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video file: '{self.video_path}'")

        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        cap_fps = self._cap.get(cv2.CAP_PROP_FPS)
        if cap_fps and cap_fps > 0:
            self._fps = float(cap_fps)

        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True, name="XVISION-LocalVideoReader")
        self._thread.start()
        self._notify("STREAMING", "Local video stream active.")

    def _read_loop(self) -> None:
        delay = 1.0 / max(10.0, self._fps)
        while self._running:
            start_t = time.time()
            if self._cap is None:
                break
            ret, frame = self._cap.read()
            if not ret:
                # static video: loop playback from the beginning
                if self._cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.05)
                    continue
                time.sleep(0.05)
                continue

            if self.target_width and self.target_height:
                frame = resize_to_fit(frame, self.target_width, self.target_height)

            with self._lock:
                self._latest_frame = frame
                self._frame_id += 1

            if self.frame_callback:
                try:
                    self.frame_callback(self._frame_id)
                except Exception:
                    pass

            elapsed = time.time() - start_t
            time.sleep(max(0.001, delay - elapsed))

    def read_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_frame

    def get_latest_frame(self) -> Tuple[int, Optional[np.ndarray]]:
        """Return a stable frame snapshot; readers replace frames, never mutate them."""
        with self._lock:
            return self._frame_id, self._latest_frame

    @property
    def fps(self) -> float:
        return self._fps

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
