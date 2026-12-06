"""Live pipeline service: capture -> detect -> track -> render -> WS broadcast.

Decoupled threads per the demo architecture: reader thread (latest frame),
inference worker thread (skips stale frames by id), asyncio broadcast loop.
Telemetry is the demo's JSON contract; inference events stay plain dicts.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Set

from .detector import Detector, Detection
from .reid import Embedder
from .stream.videolocal import LocalVideoReader
from .stream.youtube import YouTubeStreamReader, youtube_available
from .tracking import Tracker, TrackedBox

JPEG_QUALITY = 60
TARGET_WIDTH = 960
TARGET_HEIGHT = 540
logger = logging.getLogger(__name__)

_PALETTE = [
    (244, 67, 54),   # red
    (33, 150, 243),  # blue
    (76, 175, 80),   # green
    (255, 152, 0),   # orange
    (156, 39, 176),  # purple
    (0, 188, 212),   # cyan
    (255, 235, 59),  # yellow
    (233, 30, 99),   # pink
]


def _track_color(track_id: int) -> tuple[int, int, int]:
    return _PALETTE[track_id % len(_PALETTE)]


def _draw_tracks(frame, tracks: list[TrackedBox], fps: float):
    import cv2
    import numpy as np

    annotated = frame.copy()
    for track in tracks:
        color = _track_color(track.track_id)
        x1, y1, x2, y2 = map(int, track.box)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        label = f"person #{track.track_id} ({track.score:.2f})"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tag_y1 = max(0, y1 - h - 8)
        cv2.rectangle(annotated, (x1, tag_y1), (x1 + w + 8, tag_y1 + h + 8), color, -1)
        cv2.putText(
            annotated, label, (x1 + 4, tag_y1 + h + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )

    hud_x, hud_y, hud_w, hud_h = 12, 12, 220, 48
    if annotated.shape[0] >= hud_y + hud_h and annotated.shape[1] >= hud_x + hud_w:
        roi = annotated[hud_y : hud_y + hud_h, hud_x : hud_x + hud_w]
        hud_bg = np.full_like(roi, (20, 20, 24))
        cv2.addWeighted(hud_bg, 0.75, roi, 0.25, 0, roi)

    hud_text = f"FPS: {fps:.1f} | People: {len(tracks)}"
    cv2.putText(annotated, hud_text, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2, cv2.LINE_AA)
    return annotated


def _encode_jpeg(frame, quality: int = JPEG_QUALITY) -> bytes:
    import cv2

    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG")
    return buffer.tobytes()


class LiveService:
    """Owns the running live pipeline and the WS subscriber set."""

    def __init__(self) -> None:
        self._reader = None
        self.detector: Optional[Detector] = None
        self.embedder: Optional[Embedder] = None
        self._tracker: Optional[Tracker] = None

        self._active_source: Optional[dict[str, str]] = None
        self._is_running = False
        self._task: Optional[asyncio.Task] = None
        self._subscribers: Set[Any] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        self._inference_thread: Optional[threading.Thread] = None
        self._tracks_lock = threading.Lock()
        self._latest_tracks: list[TrackedBox] = []
        self._frame_event: Optional[asyncio.Event] = None
        self._render_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="render"
        )

        self.current_fps: float = 0.0
        self.inference_fps: float = 0.0
        self.active_tracks_count: int = 0
        self.total_processed_frames: int = 0
        self.current_stage: str = "IDLE"
        self.status_message: str = "Standby - no active stream"
        self.last_error: Optional[str] = None

    # --- status ------------------------------------------------------------------

    def is_running(self) -> bool:
        return self._is_running

    def get_status(self) -> dict[str, Any]:
        return {
            "running": self._is_running,
            "source": self._active_source,
            "stage": self.current_stage,
            "status_message": self.status_message,
            "fps": round(self.current_fps, 1),
            "inference_fps": round(self.inference_fps, 1),
            "active_tracks": self.active_tracks_count,
            "processed_frames": self.total_processed_frames,
            "subscribers": len(self._subscribers),
            "detector_loaded": self.detector is not None,
            "reid_loaded": self.embedder is not None,
            "last_error": self.last_error,
        }

    # --- subscribers -----------------------------------------------------------------

    async def add_subscriber(self, websocket) -> None:
        self._subscribers.add(websocket)

    def remove_subscriber(self, websocket) -> None:
        self._subscribers.discard(websocket)

    async def _broadcast_status(self, payload: dict[str, Any]) -> None:
        if not self._subscribers:
            return
        dead: list[Any] = []
        for ws in list(self._subscribers):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.remove_subscriber(ws)

    async def _broadcast_frame(self, jpeg_bytes: bytes, metadata: Optional[dict]) -> None:
        if not self._subscribers:
            return
        subscribers = list(self._subscribers)

        async def send(ws) -> None:
            await asyncio.wait_for(ws.send_bytes(jpeg_bytes), timeout=2.0)
            if metadata is not None:
                await asyncio.wait_for(ws.send_json(metadata), timeout=2.0)

        results = await asyncio.gather(*[send(ws) for ws in subscribers], return_exceptions=True)
        for ws, res in zip(subscribers, results):
            if isinstance(res, Exception):
                self.remove_subscriber(ws)

    # --- lifecycle ---------------------------------------------------------------------

    async def start_stream(
        self,
        source: dict[str, str],
        detector: Detector,
        embedder: Optional[Embedder],
    ) -> None:
        if self._is_running or self._reader is not None or self._inference_thread is not None:
            await self.stop_stream()

        self._active_source = source
        self._is_running = True
        self.last_error = None
        self.current_stage = "STARTING"
        self.status_message = "Initiating stream..."
        self._tracker = None
        self.detector = detector
        self.embedder = embedder
        with self._tracks_lock:
            self._latest_tracks = []
        self._loop = asyncio.get_running_loop()
        self._frame_event = asyncio.Event()

        await self._broadcast_status({"type": "status", "stage": "CONNECTING", "message": "Opening stream..."})

        try:
            loop = asyncio.get_running_loop()

            def build_reader():
                source_type = source.get("type")
                match source_type:
                    case "file":
                        return LocalVideoReader(
                            video_path=source["path"],
                            target_width=TARGET_WIDTH,
                            target_height=TARGET_HEIGHT,
                            status_callback=self._on_reader_status,
                            frame_callback=self._on_reader_frame,
                        )
                    case "youtube":
                        if not youtube_available():
                            raise RuntimeError(
                                "YouTube source requires the optional extra: install xvision[youtube]"
                            )
                        return YouTubeStreamReader(
                            youtube_url=source["url"],
                            target_width=TARGET_WIDTH,
                            target_height=TARGET_HEIGHT,
                            status_callback=self._on_reader_status,
                            frame_callback=self._on_reader_frame,
                        )
                    case _:
                        raise ValueError(f"Unknown source type: '{source_type}'")

            self._reader = await loop.run_in_executor(None, build_reader)
            await loop.run_in_executor(None, self._reader.start)
            self._tracker = Tracker(embedder=embedder, frame_rate=getattr(self._reader, "fps", 30.0))

            self._inference_thread = threading.Thread(
                target=self._inference_worker, daemon=True, name="XVISION-InferenceWorker"
            )
            self._inference_thread.start()

            self._task = asyncio.create_task(self._pipeline_loop())
        except Exception as e:
            self._is_running = False
            if self._reader is not None:
                reader, self._reader = self._reader, None
                try:
                    await loop.run_in_executor(None, reader.stop)
                except Exception:
                    logger.exception("Failed to stop video reader after startup failure")
            self.current_stage = "ERROR"
            self.status_message = str(e)
            self.last_error = str(e)
            await self._broadcast_status({"type": "status", "stage": "ERROR", "message": f"Failed to start stream: {str(e)}"})
            raise

    async def stop_stream(self) -> None:
        self._is_running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._reader is not None:
            reader, self._reader = self._reader, None
            await asyncio.get_running_loop().run_in_executor(None, reader.stop)

        if self._inference_thread is not None:
            thread = self._inference_thread
            await asyncio.get_running_loop().run_in_executor(None, thread.join, 2.0)
            if thread.is_alive():
                logger.error("Inference worker did not stop within timeout")
                self.last_error = "Inference worker did not stop within timeout"
            else:
                self._inference_thread = None

        self._active_source = None
        self.current_fps = 0.0
        self.inference_fps = 0.0
        self.active_tracks_count = 0
        self.current_stage = "STOPPED"
        self.status_message = "Stream stopped"
        await self._broadcast_status({"type": "status", "stage": "STOPPED", "message": "Stream stopped by user"})

    # --- worker threads ------------------------------------------------------------------

    def _on_reader_status(self, stage: str, message: str) -> None:
        self.current_stage = stage
        self.status_message = message
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(
                lambda: asyncio.create_task(
                    self._broadcast_status({"type": "status", "stage": stage, "message": message})
                )
            )

    def _on_reader_frame(self, frame_id: int) -> None:
        if self._frame_event is not None and self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._frame_event.set)

    async def _stop_reader_after_worker_failure(self) -> None:
        reader = self._reader
        self._reader = None
        if reader is not None:
            try:
                await asyncio.get_running_loop().run_in_executor(None, reader.stop)
            except Exception:
                logger.exception("Failed to stop reader after inference worker failure")

    def _inference_worker(self) -> None:
        """Background thread running detection + tracking (stale frames skipped by id)."""
        last_inferred_frame_id = -1
        inf_timer = time.monotonic()
        inf_count = 0

        while self._is_running and self._reader is not None:
            try:
                frame_id, frame = self._reader.get_latest_frame()
                if frame is None or frame_id == last_inferred_frame_id:
                    time.sleep(0.003)
                    continue

                last_inferred_frame_id = frame_id

                detections: list[Detection] = self.detector.detect(frame)
                fps = max(float(getattr(self._reader, "fps", 30.0)), 1.0)
                active_tracks = self._tracker.update(frame, detections, timestamp=frame_id / fps)

                with self._tracks_lock:
                    self._latest_tracks = active_tracks
                self.active_tracks_count = len(active_tracks)

                inf_count += 1
                now = time.monotonic()
                if now - inf_timer >= 1.0:
                    self.inference_fps = inf_count / (now - inf_timer)
                    inf_count = 0
                    inf_timer = now
            except Exception as exc:
                logger.exception("Inference worker failed")
                self.last_error = f"Inference failed: {exc}"
                self.current_stage = "ERROR"
                self.status_message = self.last_error
                self._is_running = False
                if self._loop is not None and self._loop.is_running():
                    payload = {"type": "status", "stage": "ERROR", "message": self.last_error}
                    self._loop.call_soon_threadsafe(
                        lambda: (
                            asyncio.create_task(self._broadcast_status(payload)),
                            asyncio.create_task(self._stop_reader_after_worker_failure()),
                        )
                    )
                break

    async def _pipeline_loop(self) -> None:
        """Broadcast loop operating at display frame rate (up to 30 FPS)."""
        fps_timer = time.monotonic()
        fps_frame_count = 0
        last_broadcast_frame_id = -1
        last_telemetry_time = 0.0
        loop = asyncio.get_running_loop()

        while self._is_running and self._reader is not None:
            frame_id, frame = self._reader.get_latest_frame()
            if frame is None or frame_id == last_broadcast_frame_id:
                if self._frame_event is not None:
                    try:
                        await asyncio.wait_for(self._frame_event.wait(), timeout=0.035)
                        self._frame_event.clear()
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(0.003)
                continue

            last_broadcast_frame_id = frame_id

            with self._tracks_lock:
                tracks = list(self._latest_tracks)

            def render_step():
                annotated = _draw_tracks(frame, tracks, fps=self.current_fps)
                return _encode_jpeg(annotated)

            try:
                jpeg_data = await loop.run_in_executor(self._render_executor, render_step)
            except Exception:
                logger.exception("Failed to render or encode inference frame")
                await asyncio.sleep(0.01)
                continue

            self.total_processed_frames += 1
            fps_frame_count += 1
            now = time.monotonic()
            if now - fps_timer >= 1.0:
                self.current_fps = fps_frame_count / (now - fps_timer)
                fps_frame_count = 0
                fps_timer = now

            # telemetry throttled to ~10 Hz to eliminate WS backpressure
            should_send_telemetry = (now - last_telemetry_time >= 0.1) or (self.total_processed_frames % 3 == 0)
            metadata = None
            if should_send_telemetry:
                last_telemetry_time = now
                metadata = {
                    "type": "telemetry",
                    "fps": round(self.current_fps, 1),
                    "inference_fps": round(self.inference_fps, 1),
                    "active_tracks": len(tracks),
                    "frame_count": self.total_processed_frames,
                    "tracks": [
                        {
                            "id": t.track_id,
                            "class": "person",
                            "class_id": 0,
                            "box": [round(c, 1) for c in t.box],
                            "score": round(t.score, 2),
                        }
                        for t in tracks
                    ],
                }

            await self._broadcast_frame(jpeg_data, metadata)
            await asyncio.sleep(0.001)
