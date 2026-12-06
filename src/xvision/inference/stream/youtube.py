"""YouTube ingest via pytubefix (optional extra: `xvision[youtube]`).

SABR fMP4 chunks -> ring buffer -> local HTTP 206 server -> fake URL consumed
by OpenCV/FFmpeg (theory documented in the old demo report).
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
from .frames import resize_to_fit

logger = logging.getLogger(__name__)

_FFMPEG_OPTIONS = (
    "user_agent;Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36|timeout;8000000"
)
_FFMPEG_OPTIONS_LOCK = threading.Lock()

try:
    from pytubefix import YouTube
    from pytubefix.sabr.core.server_abr_stream import ServerAbrStream

    _PYTUBEFIX_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without the extra
    YouTube = None  # type: ignore[assignment]
    ServerAbrStream = None  # type: ignore[assignment]
    _PYTUBEFIX_AVAILABLE = False


def youtube_available() -> bool:
    return _PYTUBEFIX_AVAILABLE


class SABRStreamingBridge:
    """Streams pytubefix SABR fMP4 chunks with HTTP Range support for OpenCV FFmpeg."""

    def __init__(self, stream, yt):
        self.stream = stream
        self.yt = yt
        self._running = True
        self.total_bytes = stream.filesize or (50 * 1024 * 1024)
        self.buffer = bytearray()
        self.buffer_lock = threading.Lock()
        self.producer_thread: Optional[threading.Thread] = None
        self.server: Optional[ThreadingHTTPServer] = None
        self.server_thread: Optional[threading.Thread] = None
        self.port: Optional[int] = None

    def _producer_loop(self):
        def write_chunk(chunk, _):
            if not self._running:
                raise StopIteration("Bridge stopped")
            if chunk:
                with self.buffer_lock:
                    self.buffer.extend(chunk)

        try:
            sabr = ServerAbrStream(
                stream=self.stream,
                write_chunk=write_chunk,
                monostate=self.yt.stream_monostate,
            )
            sabr.start()
        except Exception as ex:
            logger.debug("ServerAbrStream producer loop ended: %s", ex)

    def start(self) -> str:
        bridge = self

        self.producer_thread = threading.Thread(target=self._producer_loop, daemon=True)
        self.producer_thread.start()

        # pre-buffer initial header chunks (200 KB) so the MP4 container is ready
        timeout_t = time.time() + 4.0
        while time.time() < timeout_t and len(self.buffer) < 200 * 1024 and self._running:
            time.sleep(0.02)

        class RangeStreamHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                range_header = self.headers.get("Range")
                start = 0
                if range_header:
                    match = re.search(r"bytes=(\d+)-", range_header)
                    if match:
                        start = int(match.group(1))

                # wait if requested range has not yet arrived
                wait_deadline = time.time() + 5.0
                while len(bridge.buffer) <= start and time.time() < wait_deadline and bridge._running:
                    time.sleep(0.02)

                if start >= bridge.total_bytes or start > len(bridge.buffer):
                    self.send_error(416, "Requested byte range is unavailable")
                    return
                end = bridge.total_bytes - 1
                if range_header:
                    end_match = re.search(r"bytes=\d+-(\d*)", range_header)
                    if end_match and end_match.group(1):
                        end = min(int(end_match.group(1)), end)
                if end < start:
                    self.send_error(416, "Invalid byte range")
                    return

                if start > 0:
                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{bridge.total_bytes}")
                    self.send_header("Content-Length", str(end - start + 1))
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(end + 1))
                    self.end_headers()

                pos = start
                while bridge._running and pos <= end:
                    with bridge.buffer_lock:
                        available = len(bridge.buffer)
                        data = bytes(bridge.buffer[pos : min(pos + 65536, end + 1)]) if pos < available else None

                    if data:
                        try:
                            self.wfile.write(data)
                            self.wfile.flush()
                            pos += len(data)
                        except Exception:
                            break
                    else:
                        if not bridge.producer_thread.is_alive() and pos >= available:
                            break
                        time.sleep(0.02)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), RangeStreamHandler)
        self.port = self.server.server_port
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        return f"http://127.0.0.1:{self.port}/sabr_stream.mp4"

    def stop(self):
        self._running = False
        if self.server:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass
            self.server = None
        if self.server_thread is not None and self.server_thread.is_alive():
            self.server_thread.join(timeout=1.0)
        if self.producer_thread is not None and self.producer_thread.is_alive():
            self.producer_thread.join(timeout=1.0)


class YouTubeStreamReader:
    def __init__(
        self,
        youtube_url: str,
        target_width: int = 960,
        target_height: int = 540,
        status_callback: Optional[Callable[[str, str], None]] = None,
        frame_callback: Optional[Callable[[int], None]] = None,
    ):
        # strip playlist/radio params from single-video URLs
        if "&list=" in youtube_url:
            youtube_url = youtube_url.split("&list=")[0]
        self.youtube_url = youtube_url
        self.target_width = target_width
        self.target_height = target_height
        self.status_callback = status_callback
        self.frame_callback = frame_callback
        self._direct_url: Optional[str] = None
        self._sabr_bridge: Optional[SABRStreamingBridge] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._fps = 30.0
        self._is_live = False
        self._thread: Optional[threading.Thread] = None

    def _notify(self, stage: str, message: str) -> None:
        if self.status_callback:
            try:
                self.status_callback(stage, message)
            except Exception:
                pass

    def extract_stream_url(self) -> str:
        """Resolve a direct URL or bridge the SABR fMP4 stream via pytubefix."""
        logger.info("Extracting stream with pytubefix for %s", self.youtube_url)
        self._notify("RESOLVING", "Connecting to YouTube and resolving stream metadata...")
        yt = YouTube(self.youtube_url, client="WEB")

        if hasattr(yt, "streaming_data") and isinstance(yt.streaming_data, dict):
            hls_url = yt.streaming_data.get("hlsManifestUrl")
            if hls_url:
                self._direct_url = hls_url
                self._is_live = True
                logger.info("Found YouTube live HLS stream: %s", hls_url)
                self._notify("FOUND_STREAM", "Found live HLS stream.")
                return self._direct_url

        self._notify("SELECTING_STREAM", "Filtering video streams and selecting best format...")
        stream = (
            yt.streams.filter(res="720p", file_extension="mp4").first()
            or yt.streams.filter(res="1080p", file_extension="mp4").first()
            or yt.streams.filter(res="480p", file_extension="mp4").first()
            or yt.streams.filter(res="360p", file_extension="mp4").first()
            or yt.streams.filter(file_extension="mp4").order_by("resolution").desc().first()
            or yt.streams.filter(progressive=True).order_by("resolution").desc().first()
            or yt.streams.get_highest_resolution()
            or yt.streams.first()
        )

        if not stream:
            raise RuntimeError(f"No video streams found for URL: {self.youtube_url}")

        raw_fps = getattr(stream, "fps", None)
        if raw_fps:
            try:
                self._fps = float(str(raw_fps).lower().replace("fps", "").strip())
            except (ValueError, TypeError):
                pass

        if getattr(stream, "is_sabr", False):
            logger.info(
                "Selected SABR stream (itag=%s, res=%s). Starting SABR streaming bridge...",
                stream.itag,
                stream.resolution,
            )
            self._notify("INITIALIZING_SABR", f"Initializing SABR real-time stream ({stream.resolution})...")
            self._sabr_bridge = SABRStreamingBridge(stream=stream, yt=yt)
            self._direct_url = self._sabr_bridge.start()
        else:
            logger.info("Selected direct stream (itag=%s, res=%s).", stream.itag, stream.resolution)
            self._notify("FOUND_STREAM", f"Selected direct progressive stream ({stream.resolution}).")
            self._direct_url = stream.url

        self._is_live = False
        return self._direct_url

    def start(self):
        if not self._direct_url:
            self.extract_stream_url()

        self._notify("BUFFERING", "Opening video stream & buffering initial frames...")
        self._cap = self._open_capture(self._direct_url, cv2.CAP_FFMPEG)
        if not self._cap.isOpened():
            self._cap = self._open_capture(self._direct_url)

        if not self._cap.isOpened():
            raise RuntimeError("Failed to open video stream via OpenCV VideoCapture")

        # minimize capture latency by dropping the internal buffer queue
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        cap_fps = self._cap.get(cv2.CAP_PROP_FPS)
        if cap_fps and cap_fps > 0:
            self._fps = float(cap_fps)

        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True, name="XVISION-YouTubeReader")
        self._thread.start()
        self._notify("STREAMING", "Video stream active. Running detection and tracking...")

    @staticmethod
    def _open_capture(url: str, backend: int | None = None) -> cv2.VideoCapture:
        # OpenCV only reads FFmpeg options from the process environment. Scope
        # the change to capture construction instead of mutating it on import.
        with _FFMPEG_OPTIONS_LOCK:
            previous = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = _FFMPEG_OPTIONS
            try:
                if backend is None:
                    return cv2.VideoCapture(url)
                return cv2.VideoCapture(url, backend)
            finally:
                if previous is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = previous

    def _read_loop(self):
        delay = 1.0 / max(10.0, self._fps)
        while self._running:
            start_t = time.time()
            if self._cap is None:
                break
            ret, frame = self._cap.read()
            if not ret:
                # static video reaches the end: loop playback from the beginning
                if not self._is_live and self._cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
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

            if self._is_live:
                time.sleep(0.001)
            else:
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

    def stop(self):
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._sabr_bridge is not None:
            self._sabr_bridge.stop()
            self._sabr_bridge = None
