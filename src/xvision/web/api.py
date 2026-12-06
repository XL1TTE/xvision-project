"""Forge endpoints — the web server's client wrapper around pipeline jobs.

Client responsibilities handled here: background thread for one forge job at a
time, busy flag (409 contract), cancellation endpoint, WS event bridging.
The pipelines themselves stay pure jobs: config + event sink + token in, result out.
"""
from __future__ import annotations

import asyncio
import hashlib
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect
from PIL import Image

from xvision.core.cancellation import CancellationTokenSource
from xvision.core.codec import (
    AppEvent,
    ErrorEvent,
    EventCodec,
    WorkerExitedEvent,
    WorkerStartedEvent,
)
from xvision.core.events import Event
from xvision.forge.data import classify_media, detect_source, resolve_frame_provider
from xvision.forge.export import (
    DEFAULT_DETECTOR_NAME,
    DEFAULT_REID_NAME,
    export_reid,
    export_yolo_detector,
)
from xvision.forge.pipeline import (
    EvaluationPipelineConfig,
    TrainingPipelineConfig,
    run_evaluation_pipeline,
    run_training_pipeline,
)
from xvision.forge.session import SessionManager, SessionRecord
from xvision.forge.yolo.trainer import VARIANT_WEIGHTS
from xvision.inference.artifacts import ArtifactRejected, validate_embedder, validate_detector
from xvision.inference.detector import Detector
from xvision.inference.reid import Embedder
from xvision.inference.service import LiveService
from xvision.inference.stream.youtube import youtube_available

router = APIRouter()

UPLOADS_DIR = Path.cwd() / "uploads"
UPLOAD_KINDS = {"datasets": "datasets", "annotations": "annotations", "videos": "videos"}
MAX_TRAINING_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB upload cap


# --- background task holder (client concern: one forge job at a time) ----------------


class ForegroundTask:
    """Holds one forge job in a daemon thread of the server process.

    The busy flag is authoritative here (a single dashboard instance is
    guaranteed by the web layer's machine mutex). Threads cannot be force-killed:
    stop cooperates via the token, then gives up after the timeout.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cts: CancellationTokenSource[str] | None = None
        self._task_type: str | None = None
        self._session_id: str | None = None

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def describe(self) -> dict[str, Any]:
        return {
            "running": self.is_running(),
            "task_type": self._task_type if self.is_running() else None,
            "session_id": self._session_id if self.is_running() else None,
        }

    def start(
        self,
        task_type: str,
        session_id: str,
        job: Callable[[Any, Callable[[AppEvent], None]], None],
        on_event: Callable[[AppEvent], None],
    ) -> bool:
        """Starts the job in a background thread. False when one is already running."""
        with self._lock:
            if self.is_running():
                return False
            cts = CancellationTokenSource[str]()
            self._cts = cts
            self._task_type = task_type
            self._session_id = session_id

            def runner() -> None:
                on_event(WorkerStartedEvent(task_type=task_type, session_id=session_id))
                exit_code = 0
                try:
                    job(cts.token, on_event)
                except Exception as err:  # surface to the console, keep server alive
                    exit_code = 1
                    on_event(
                        ErrorEvent(
                            message=str(err),
                            error_type=err.__class__.__name__,
                            stage=task_type,
                            traceback=traceback.format_exc(),
                            session_id=session_id,
                            timestamp=time.time(),
                        )
                    )
                finally:
                    on_event(WorkerExitedEvent(exit_code=exit_code))
                    with self._lock:
                        self._thread = None
                        self._cts = None
                        self._task_type = None
                        self._session_id = None

            self._thread = threading.Thread(target=runner, name=f"XVISION-{task_type}", daemon=True)
            self._thread.start()
            return True

    def cancel(self, reason: str = "Operation cancelled by user") -> bool:
        with self._lock:
            if not self.is_running() or self._cts is None:
                return False
            self._cts.cancel(reason)
            return True


task = ForegroundTask()
live = LiveService()

ARTIFACTS_DIR = Path.cwd() / "uploads" / "artifacts"
MAX_ARTIFACT_BYTES = 200 * 1024 * 1024


# --- WS connection management ---------------------------------------------------------


class ConnectionManager:
    """WS client set with dead-connection pruning (old xvisor contract)."""

    def __init__(self) -> None:
        self._connections: list[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._connections.append(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            if ws in self._connections:
                self._connections.remove(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            connections = list(self._connections)
        dead: list[WebSocket] = []
        for ws in connections:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            await self.disconnect(ws)


events_hub = ConnectionManager()
_loop: asyncio.AbstractEventLoop | None = None


def _threadsafe_broadcast(event: Any) -> None:
    """Bridges worker-thread events into the asyncio loop.

    Accepts typed AppEvents (from ForegroundTask/pipelines) and wire dicts;
    serializes the former so WS clients always receive JSON.
    """
    if _loop is None:
        return

    wire_event = event if isinstance(event, dict) else EventCodec.serialize(event)

    def schedule() -> None:
        asyncio.create_task(events_hub.broadcast(wire_event))

    _loop.call_soon_threadsafe(schedule)


def bind_loop(loop: asyncio.AbstractEventLoop) -> None:
    global _loop
    _loop = loop


def _bus(on_event: Callable[[AppEvent], None]) -> Event[AppEvent]:
    bus = Event[AppEvent]()
    bus += on_event
    return bus


def _session_or_404(session_id: str) -> SessionRecord:
    try:
        return SessionManager(Path.cwd()).get(session_id)
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err


# --- device -----------------------------------------------------------------------------


@router.get("/api/device")
def get_device() -> dict[str, Any]:
    import platform

    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "type": "cuda",
            "name": props.name,
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        }
    return {"type": "cpu", "name": platform.processor() or "Unknown CPU"}


# --- sessions ----------------------------------------------------------------------------


@router.get("/api/sessions")
def list_sessions() -> list[dict[str, Any]]:
    manager = SessionManager(Path.cwd())
    out = []
    for rec in manager.list():
        last_loss, best_loss = rec.read_losses()
        out.append(
            {
                "session_id": rec.metadata.session_id,
                "name": rec.metadata.name,
                "architecture": rec.metadata.architecture,
                "created_at": rec.metadata.created_at,
                "last_loss": last_loss,
                "best_loss": best_loss,
                "has_checkpoint": rec.latest_checkpoint() is not None,
            }
        )
    return out


@router.post("/api/sessions")
def create_session(body: dict[str, Any]) -> dict[str, Any]:
    name = str(body.get("name", "")).strip()
    architecture = str(body.get("architecture", "yolo_v8_n"))
    if not name:
        raise HTTPException(status_code=422, detail="Session name is required")
    if architecture not in VARIANT_WEIGHTS:
        raise HTTPException(status_code=422, detail=f"Unsupported architecture '{architecture}'")
    manager = SessionManager(Path.cwd())
    rec = manager.create(name=name, architecture=architecture)
    return {
        "session_id": rec.metadata.session_id,
        "name": rec.metadata.name,
        "architecture": rec.metadata.architecture,
        "created_at": rec.metadata.created_at,
    }


@router.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    rec = _session_or_404(session_id)
    last_loss, best_loss = rec.read_losses()
    return {
        "session_id": rec.metadata.session_id,
        "name": rec.metadata.name,
        "architecture": rec.metadata.architecture,
        "created_at": rec.metadata.created_at,
        "last_loss": last_loss,
        "best_loss": best_loss,
        "has_checkpoint": rec.latest_checkpoint() is not None,
        "resume_capable_epoch": rec.checkpoint_epoch(),
    }


# --- data upload (training data: video or zip, capped at 2 GB) ----------------------------


@router.post("/api/uploads/data")
async def upload_training_data(file: UploadFile, kind: str = "datasets") -> dict[str, Any]:
    folder = UPLOAD_KINDS.get(kind)
    if folder is None:
        raise HTTPException(
            status_code=422, detail=f"Unknown upload kind '{kind}' (expected one of {sorted(UPLOAD_KINDS)})"
        )
    target_dir = UPLOADS_DIR / folder
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / file.filename
    written = 0
    try:
        with target.open("wb") as sink:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_TRAINING_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Upload exceeds the 2 GB cap")
                sink.write(chunk)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    return {"path": str(target), "size": written}


@router.get("/api/uploads")
def list_uploads(kind: str = "datasets") -> dict[str, Any]:
    """Previously uploaded files of a kind, newest first — the picker's history."""
    folder = UPLOAD_KINDS.get(kind)
    if folder is None:
        raise HTTPException(status_code=422, detail=f"Unknown upload kind '{kind}'")
    directory = UPLOADS_DIR / folder
    if not directory.is_dir():
        return {"files": []}
    files = [
        {
            "name": f.name,
            "path": str(f),
            "size": f.stat().st_size,
            "uploaded_at": f.stat().st_mtime,
        }
        for f in directory.glob("*")
        if f.is_file()
    ]
    files.sort(key=lambda entry: entry["uploaded_at"], reverse=True)
    return {"files": files}


# --- task endpoints ------------------------------------------------------------------------


@router.get("/api/task/status")
def task_status() -> dict[str, Any]:
    return task.describe()


@router.post("/api/train")
def start_train(body: dict[str, Any]) -> dict[str, Any]:
    session_id = str(body.get("session_id", ""))
    _session_or_404(session_id)

    data_path = Path(str(body.get("data_path", "")))
    annotations_path = Path(str(body.get("annotations_path", "")))
    if not data_path.is_file() and not data_path.is_dir():
        raise HTTPException(status_code=422, detail=f"Data source not found: '{data_path}'")
    if not annotations_path.is_file():
        raise HTTPException(status_code=422, detail=f"Annotations not found: '{annotations_path}'")

    config = TrainingPipelineConfig(
        session_id=session_id,
        session_base_dir=Path.cwd(),
        data_path=data_path,
        annotations_path=annotations_path,
        epochs=int(body.get("epochs", 5)),
        batch_size=body.get("batch_size"),
        learning_rate=float(body.get("learning_rate", 0.01)),
        resume=bool(body.get("resume", False)),
    )

    def job(token, on_event) -> None:
        run_training_pipeline(config, event_channel=_bus(on_event), cancellation_token=token)

    started = task.start("train", session_id, job, _threadsafe_broadcast)
    if not started:
        raise HTTPException(status_code=409, detail="A forge task is already running")
    if live.is_running():
        raise HTTPException(status_code=409, detail="Live inference is streaming — stop it before training (training has priority)")
    return {"started": True, "task": task.describe()}


@router.post("/api/test")
def start_test(body: dict[str, Any]) -> dict[str, Any]:
    session_id = str(body.get("session_id", ""))
    rec = _session_or_404(session_id)
    if rec.latest_checkpoint() is None:
        raise HTTPException(status_code=422, detail="Session has no checkpoints to evaluate")

    data_path = Path(str(body.get("data_path", "")))
    annotations_path = Path(str(body.get("annotations_path", "")))
    if not data_path.is_file() and not data_path.is_dir():
        raise HTTPException(status_code=422, detail=f"Data source not found: '{data_path}'")
    if not annotations_path.is_file():
        raise HTTPException(status_code=422, detail=f"Annotations not found: '{annotations_path}'")

    config = EvaluationPipelineConfig(
        session_id=session_id,
        session_base_dir=Path.cwd(),
        data_path=data_path,
        annotations_path=annotations_path,
        batch_size=int(body.get("batch_size", 4)),
        confidence_threshold=float(body.get("confidence_threshold", 0.25)),
    )

    def job(token, on_event) -> None:
        run_evaluation_pipeline(config, event_channel=_bus(on_event), cancellation_token=token)

    started = task.start("test", session_id, job, _threadsafe_broadcast)
    if not started:
        raise HTTPException(status_code=409, detail="A forge task is already running")
    if live.is_running():
        raise HTTPException(status_code=409, detail="Live inference is streaming — stop it before evaluation")
    return {"started": True, "task": task.describe()}


@router.post("/api/stop")
def stop_task() -> dict[str, Any]:
    stopped = task.cancel()
    if not stopped:
        raise HTTPException(status_code=409, detail="No running task to stop")
    return {"stopping": True}


# --- sample frame (benchmark FrameInspector) -------------------------------------------------


@router.get("/api/sample-frame")
def sample_frame(data_path: str, frame_idx: int) -> Response:
    """Returns a sampled evaluation image or one frame from a media source."""
    try:
        path = Path(data_path)
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
        else:
            source = detect_source(data_path)
            media = classify_media(source)
            provider = resolve_frame_provider(media)
            rgb = np.asarray(provider.get_frame(frame_idx))
    except (FileNotFoundError, OSError, ValueError, IndexError) as err:
        raise HTTPException(status_code=404, detail=str(err)) from err

    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    if not ok:
        raise HTTPException(status_code=500, detail="Frame encoding failed")
    return Response(content=encoded.tobytes(), media_type="image/jpeg")


# --- export -----------------------------------------------------------------------------------


@router.post("/api/export")
def export_session(body: dict[str, Any]) -> dict[str, Any]:
    """Exports the session detector; optional standalone ReID encoder."""
    session_id = str(body.get("session_id", ""))
    rec = _session_or_404(session_id)
    weights = rec.latest_checkpoint()
    if weights is None:
        raise HTTPException(status_code=422, detail="Session has no checkpoints to export")

    include_reid = bool(body.get("include_reid", False))
    try:
        detector = export_yolo_detector(weights, rec.exports_dir / DEFAULT_DETECTOR_NAME)
        reid = export_reid(rec.exports_dir / DEFAULT_REID_NAME) if include_reid else None
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Export failed: {err}") from err

    return {
        "detector": _artifact_entry(detector),
        "reid": _artifact_entry(reid) if reid else None,
    }


@router.post("/api/export/reid")
def export_reid_standalone() -> dict[str, Any]:
    """Standalone ReID export — not session-bound."""
    out_dir = Path.cwd() / ".exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        reid = export_reid(out_dir / DEFAULT_REID_NAME)
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"ReID export failed: {err}") from err
    return {"reid": _artifact_entry(reid)}


def _artifact_entry(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return {
        "name": path.name,
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


@router.get("/api/download/{session_id}/{file_name}")
def download_artifact(session_id: str, file_name: str) -> Response:
    directory = (
        (Path.cwd() / ".exports") if session_id == "global" else _session_or_404(session_id).exports_dir
    )
    target = directory / file_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact not found: '{file_name}'")
    return Response(
        content=target.read_bytes(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{file_name}"'},
    )


# --- artifacts (inference intake: validation by purpose) ----------------------------------


def _classify_onnx(path: Path) -> str:
    """Auto-classifies an ONNX by probing both roles (detector first)."""
    try:
        validate_detector(path)
        return "detect"
    except ArtifactRejected:
        pass
    try:
        validate_embedder(path)
        return "embed"
    except ArtifactRejected as err:
        raise ArtifactRejected(f"'{path.name}': {err}") from err


def _artifact_scan_dirs() -> list[Path]:
    """[managed artifacts dir, global .exports, latest session export dir] per the picker contract."""
    dirs = [ARTIFACTS_DIR, Path.cwd() / ".exports"]
    sessions_dir = Path.cwd() / ".xvisor" / "sessions"
    if sessions_dir.is_dir():
        candidates = [d / "exports" for d in sessions_dir.iterdir() if d.is_dir()]
        latest = max(candidates, key=lambda d: d.stat().st_mtime, default=None)
        if latest is not None:
            dirs.append(latest)
    return [d for d in dirs if d.is_dir()]


@router.get("/api/artifacts")
def list_artifacts() -> dict[str, Any]:
    entries: dict[str, dict[str, Any]] = {}
    for directory in _artifact_scan_dirs():
        for path in sorted(directory.glob("*.onnx")):
            if path.name in entries:
                continue
            entry: dict[str, Any] = {"name": path.name, "path": str(path), "role": None}
            try:
                entry["role"] = _classify_onnx(path)
            except ArtifactRejected as err:
                entry["error"] = str(err)
            entries[path.name] = entry
    return {"artifacts": list(entries.values())}


@router.post("/api/artifacts/upload")
async def upload_artifact(file: UploadFile) -> dict[str, Any]:
    """Saves + validates an ONNX; rejected artifacts are deleted with the reason."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    target = ARTIFACTS_DIR / file.filename
    written = 0
    try:
        with target.open("wb") as sink:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > MAX_ARTIFACT_BYTES:
                    raise HTTPException(status_code=413, detail="Artifact exceeds the 200 MB cap")
                sink.write(chunk)
        role = _classify_onnx(target)
    except ArtifactRejected as err:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Artifact rejected: {err}") from err
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    return {"name": target.name, "path": str(target), "role": role}


# --- live (inference in the server process) -------------------------------------------------


@router.get("/api/live/capabilities")
def live_capabilities() -> dict[str, bool]:
    return {"youtube": youtube_available()}


@router.post("/api/live/start")
async def start_live(body: dict[str, Any]) -> dict[str, Any]:
    if task.is_running():
        raise HTTPException(
            status_code=409,
            detail="A forge task is running — inference cannot start while it occupies the GPU.",
        )

    source = dict(body.get("source", {}))
    detector_path = Path(str(body.get("detector_path", "")))
    reid_path = body.get("reid_path")

    match source.get("type"):
        case "file":
            if not Path(str(source.get("path", ""))).is_file():
                raise HTTPException(status_code=422, detail=f"Video file not found: '{source.get('path')}'")
        case "youtube":
            if not youtube_available():
                raise HTTPException(
                    status_code=422,
                    detail="YouTube source requires the optional extra: install xvision[youtube]",
                )
        case _:
            raise HTTPException(status_code=422, detail=f"Unknown source type: '{source.get('type')}'")

    if not detector_path.is_file():
        raise HTTPException(status_code=422, detail=f"Detector artifact not found: '{detector_path}'")
    try:
        detector_contract = validate_detector(detector_path)
    except ArtifactRejected as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    embedder = None
    if reid_path:
        reid_file = Path(str(reid_path))
        if not reid_file.is_file():
            raise HTTPException(status_code=422, detail=f"ReID artifact not found: '{reid_file}'")
        try:
            embedder = Embedder(validate_embedder(reid_file))
        except ArtifactRejected as err:
            raise HTTPException(status_code=422, detail=str(err)) from err

    try:
        detector = Detector(
            detector_contract,
            score_threshold=float(body.get("score_threshold", 0.25)),
        )
    except (TypeError, ValueError) as err:
        raise HTTPException(status_code=422, detail=f"Invalid detector configuration: {err}") from err
    try:
        await live.start_stream(source, detector, embedder)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start stream: {e}") from e
    return {"started": True, "source": source, "reid": embedder is not None}


@router.post("/api/live/stop")
async def stop_live() -> dict[str, Any]:
    await live.stop_stream()
    return {"stopped": True}


@router.get("/api/live/status")
def live_status() -> dict[str, Any]:
    return live.get_status()
