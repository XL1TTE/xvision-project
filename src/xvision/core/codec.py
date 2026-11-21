from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

from .events import Event


# --- System events (emitted by web/runtime layers) ---------------------------


@dataclass(frozen=True)
class StageStartEvent:
    stage: str
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class StageEndEvent:
    stage: str
    description: str
    duration_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class CancelledEvent:
    session_id: str
    reason: str
    stage: str
    epoch: Optional[int] = None
    batch_index: Optional[int] = None
    emergency_checkpoint: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class ErrorEvent:
    message: str
    error_type: str
    stage: str
    traceback: Optional[str] = None
    session_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class WorkerStartedEvent:
    task_type: str
    session_id: str
    pid: Optional[int] = None
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class WorkerExitedEvent:
    exit_code: int = 0
    timestamp: float = field(default_factory=time.time)


SystemEvent = Union[
    StageStartEvent,
    StageEndEvent,
    CancelledEvent,
    ErrorEvent,
    WorkerStartedEvent,
    WorkerExitedEvent,
]


# --- Forge events (training + evaluation) ------------------------------------
# loss_breakdown keys follow ultralytics: box_loss / cls_loss / dfl_loss.


@dataclass(frozen=True)
class TrainStartEvent:
    session_id: str
    total_epochs: int
    batch_size: int
    learning_rate: float
    device: str
    architecture: str
    resumed_from_epoch: int = 0
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class TrainEndEvent:
    session_id: str
    total_epochs_completed: int
    checkpoints: list[str]
    best_loss: Optional[float]
    status: Literal["completed", "cancelled", "failed"]
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class EpochStartEvent:
    epoch: int
    total_epochs: int
    total_batches: int
    learning_rate: float
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class EpochEndEvent:
    epoch: int
    total_epochs: int
    avg_loss: float
    epoch_duration_sec: float
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class StepEndEvent:
    epoch: int
    total_epochs: int
    batch_index: int
    total_batches: int
    loss: float
    loss_breakdown: dict[str, float]
    learning_rate: float
    step_duration_ms: float
    gpu_memory_allocated_mb: Optional[float] = None
    gpu_memory_reserved_mb: Optional[float] = None
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class CheckpointSavedEvent:
    epoch: int
    path: str
    loss: float
    is_best: bool
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class EvalStartEvent:
    session_id: str
    total_samples: int
    total_batches: int
    batch_size: int
    device: str
    confidence_threshold: float
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class EvalBatchEvent:
    batch_index: int
    total_batches: int
    batch_size: int
    duration_ms: float
    detections_found: int
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class EvalEndEvent:
    session_id: str
    ap_50: float
    ap_75: float
    map_50_95: float
    precision_50: float
    recall_50: float
    total_predictions: int
    total_ground_truths: int
    duration_sec: float
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class SampleDetectionsEvent:
    session_id: str
    frame_idx: int
    data_path: str
    predictions: list[dict[str, Any]]
    ground_truth: list[dict[str, Any]]
    timestamp: float = field(default_factory=time.time)


AppEvent = Union[SystemEvent, TrainStartEvent, TrainEndEvent, EpochStartEvent, EpochEndEvent, StepEndEvent, CheckpointSavedEvent, EvalStartEvent, EvalBatchEvent, EvalEndEvent, SampleDetectionsEvent]


class EventCodec:
    """Bidirectional serializer for domain events and wire representations.

    Wire rules (stable frontend contract):
    - 0-based indices internally, +1 on serialize / -1 on deserialize.
    - losses/AP rounded to 4 dp, durations to 2 dp.
    - discriminator: "type" on serialize; "type" or "event" on deserialize.
    """

    @staticmethod
    def serialize(event: AppEvent) -> dict[str, Any]:
        """Serializes any AppEvent into a wire dictionary with a string type discriminator."""
        match event:
            case StageStartEvent(stage=stage, description=desc, metadata=meta, timestamp=ts):
                return {
                    "type": "stage_start",
                    "stage": stage,
                    "description": desc,
                    "metadata": meta,
                    "timestamp": ts,
                }

            case StageEndEvent(stage=stage, description=desc, duration_ms=dur, metadata=meta, timestamp=ts):
                return {
                    "type": "stage_end",
                    "stage": stage,
                    "description": desc,
                    "duration_ms": dur,
                    "metadata": meta,
                    "timestamp": ts,
                }

            case TrainStartEvent(session_id=s_id, total_epochs=e, batch_size=bs, learning_rate=lr, device=dev, architecture=arch, resumed_from_epoch=r_ep, timestamp=ts):
                return {
                    "type": "train_start",
                    "session_id": s_id,
                    "total_epochs": e,
                    "batch_size": bs,
                    "lr": lr,
                    "device": dev,
                    "architecture": arch,
                    "resumed_from_epoch": r_ep,
                    "timestamp": ts,
                }

            case TrainEndEvent(session_id=s_id, total_epochs_completed=e, checkpoints=ckpts, best_loss=bl, status=st, timestamp=ts):
                return {
                    "type": "train_end",
                    "session_id": s_id,
                    "epochs_completed": e,
                    "checkpoints": ckpts,
                    "best_loss": bl,
                    "status": st,
                    "timestamp": ts,
                }

            case EpochStartEvent(epoch=ep, total_epochs=tot, total_batches=tb, learning_rate=lr, timestamp=ts):
                return {
                    "type": "epoch_start",
                    "epoch": ep + 1,
                    "total_epochs": tot,
                    "total_batches": tb,
                    "lr": lr,
                    "timestamp": ts,
                }

            case EpochEndEvent(epoch=ep, total_epochs=tot, avg_loss=loss, epoch_duration_sec=dur, timestamp=ts):
                return {
                    "type": "epoch_end",
                    "epoch": ep + 1,
                    "total_epochs": tot,
                    "avg_loss": round(loss, 4),
                    "duration_sec": round(dur, 2),
                    "timestamp": ts,
                }

            case StepEndEvent(epoch=ep, total_epochs=tot, batch_index=b_idx, total_batches=tb, loss=loss, loss_breakdown=bd, learning_rate=lr, step_duration_ms=dur, gpu_memory_allocated_mb=vram, gpu_memory_reserved_mb=vram_res, timestamp=ts):
                return {
                    "type": "step_end",
                    "epoch": ep + 1,
                    "total_epochs": tot,
                    "batch": b_idx + 1,
                    "total_batches": tb,
                    "loss": round(loss, 4),
                    "loss_breakdown": {k: round(v, 4) for k, v in bd.items()},
                    "lr": lr,
                    "step_duration_ms": round(dur, 2),
                    "gpu_memory_allocated_mb": round(vram, 2) if vram is not None else None,
                    "gpu_memory_reserved_mb": round(vram_res, 2) if vram_res is not None else None,
                    "timestamp": ts,
                }

            case CheckpointSavedEvent(epoch=ep, path=path, loss=loss, is_best=best, timestamp=ts):
                return {
                    "type": "checkpoint_saved",
                    "epoch": ep + 1,
                    "path": path,
                    "loss": round(loss, 4),
                    "is_best": best,
                    "timestamp": ts,
                }

            case CancelledEvent(session_id=s_id, reason=r, stage=st, epoch=ep, batch_index=b_idx, emergency_checkpoint=ckpt, timestamp=ts):
                return {
                    "type": "cancelled",
                    "session_id": s_id,
                    "reason": r,
                    "stage": st,
                    "epoch": (ep + 1) if ep is not None else None,
                    "batch": (b_idx + 1) if b_idx is not None else None,
                    "emergency_checkpoint": ckpt,
                    "timestamp": ts,
                }

            case ErrorEvent(message=msg, error_type=et, stage=st, traceback=tb, session_id=s_id, timestamp=ts):
                return {
                    "type": "error",
                    "message": msg,
                    "error_type": et,
                    "stage": st,
                    "traceback": tb,
                    "session_id": s_id,
                    "timestamp": ts,
                }

            case EvalStartEvent(session_id=s_id, total_samples=ts_s, total_batches=tb, batch_size=bs, device=dev, confidence_threshold=conf, timestamp=ts):
                return {
                    "type": "eval_start",
                    "session_id": s_id,
                    "total_samples": ts_s,
                    "total_batches": tb,
                    "batch_size": bs,
                    "device": dev,
                    "confidence_threshold": conf,
                    "timestamp": ts,
                }

            case EvalBatchEvent(batch_index=b_idx, total_batches=tb, batch_size=bs, duration_ms=dur, detections_found=df, timestamp=ts):
                return {
                    "type": "eval_batch",
                    "batch": b_idx + 1,
                    "total_batches": tb,
                    "batch_size": bs,
                    "duration_ms": round(dur, 2),
                    "detections_found": df,
                    "timestamp": ts,
                }

            case EvalEndEvent(session_id=s_id, ap_50=ap50, ap_75=ap75, map_50_95=m_ap, precision_50=p50, recall_50=r50, total_predictions=tp, total_ground_truths=tgt, duration_sec=dur, timestamp=ts):
                return {
                    "type": "eval_end",
                    "session_id": s_id,
                    "ap_50": round(ap50, 4),
                    "ap_75": round(ap75, 4),
                    "map_50_95": round(m_ap, 4),
                    "precision_50": round(p50, 4),
                    "recall_50": round(r50, 4),
                    "total_predictions": tp,
                    "total_ground_truths": tgt,
                    "duration_sec": round(dur, 2),
                    "timestamp": ts,
                }

            case SampleDetectionsEvent(session_id=s_id, frame_idx=f_idx, data_path=d_path, predictions=preds, ground_truth=gt, timestamp=ts):
                return {
                    "type": "sample_detections",
                    "event": "sample_detections",
                    "session_id": s_id,
                    "frame_idx": f_idx,
                    "data_path": d_path,
                    "predictions": preds,
                    "ground_truth": gt,
                    "timestamp": ts,
                }

            case WorkerStartedEvent(task_type=tt, session_id=s_id, pid=pid, timestamp=ts):
                return {
                    "type": "worker_started",
                    "task_type": tt,
                    "session_id": s_id,
                    "pid": pid,
                    "timestamp": ts,
                }

            case WorkerExitedEvent(exit_code=code, timestamp=ts):
                return {
                    "type": "worker_exit",
                    "exit_code": code,
                    "timestamp": ts,
                }

            case _:
                raise TypeError(f"Unrecognized event type for serialization: {type(event).__name__}")

    @staticmethod
    def deserialize(data: dict[str, Any]) -> AppEvent:
        """Reconstructs the concrete domain event from a wire dictionary."""
        event_type = data.get("type") or data.get("event")
        ts = data.get("timestamp", time.time())

        match event_type:
            case "stage_start":
                return StageStartEvent(
                    stage=data["stage"],
                    description=data["description"],
                    metadata=data.get("metadata", {}),
                    timestamp=ts,
                )

            case "stage_end":
                return StageEndEvent(
                    stage=data["stage"],
                    description=data["description"],
                    duration_ms=data["duration_ms"],
                    metadata=data.get("metadata", {}),
                    timestamp=ts,
                )

            case "train_start":
                return TrainStartEvent(
                    session_id=data["session_id"],
                    total_epochs=data["total_epochs"],
                    batch_size=data["batch_size"],
                    learning_rate=data.get("lr", data.get("learning_rate", 0.001)),
                    device=data["device"],
                    architecture=data["architecture"],
                    resumed_from_epoch=data.get("resumed_from_epoch", 0),
                    timestamp=ts,
                )

            case "train_end":
                return TrainEndEvent(
                    session_id=data["session_id"],
                    total_epochs_completed=data.get("epochs_completed", data.get("total_epochs_completed", 0)),
                    checkpoints=data.get("checkpoints", []),
                    best_loss=data.get("best_loss"),
                    status=data.get("status", "completed"),
                    timestamp=ts,
                )

            case "epoch_start":
                return EpochStartEvent(
                    epoch=data["epoch"] - 1,
                    total_epochs=data["total_epochs"],
                    total_batches=data["total_batches"],
                    learning_rate=data.get("lr", data.get("learning_rate", 0.001)),
                    timestamp=ts,
                )

            case "epoch_end":
                return EpochEndEvent(
                    epoch=data["epoch"] - 1,
                    total_epochs=data["total_epochs"],
                    avg_loss=data["avg_loss"],
                    epoch_duration_sec=data.get("duration_sec", data.get("epoch_duration_sec", 0.0)),
                    timestamp=ts,
                )

            case "step_end":
                return StepEndEvent(
                    epoch=data["epoch"] - 1,
                    total_epochs=data["total_epochs"],
                    batch_index=data.get("batch", data.get("batch_index", 1)) - 1,
                    total_batches=data["total_batches"],
                    loss=data["loss"],
                    loss_breakdown=data.get("loss_breakdown", {}),
                    learning_rate=data.get("lr", data.get("learning_rate", 0.001)),
                    step_duration_ms=data["step_duration_ms"],
                    gpu_memory_allocated_mb=data.get("gpu_memory_allocated_mb"),
                    gpu_memory_reserved_mb=data.get("gpu_memory_reserved_mb"),
                    timestamp=ts,
                )

            case "checkpoint_saved":
                return CheckpointSavedEvent(
                    epoch=data["epoch"] - 1,
                    path=data["path"],
                    loss=data["loss"],
                    is_best=data.get("is_best", False),
                    timestamp=ts,
                )

            case "cancelled":
                raw_epoch = data.get("epoch")
                raw_batch = data.get("batch") or data.get("batch_index")
                return CancelledEvent(
                    session_id=data.get("session_id", ""),
                    reason=data.get("reason", ""),
                    stage=data.get("stage", ""),
                    epoch=(raw_epoch - 1) if raw_epoch is not None else None,
                    batch_index=(raw_batch - 1) if raw_batch is not None else None,
                    emergency_checkpoint=data.get("emergency_checkpoint"),
                    timestamp=ts,
                )

            case "error":
                return ErrorEvent(
                    message=data.get("message", ""),
                    error_type=data.get("error_type", "RuntimeError"),
                    stage=data.get("stage", ""),
                    traceback=data.get("traceback"),
                    session_id=data.get("session_id"),
                    timestamp=ts,
                )

            case "eval_start":
                return EvalStartEvent(
                    session_id=data["session_id"],
                    total_samples=data["total_samples"],
                    total_batches=data["total_batches"],
                    batch_size=data["batch_size"],
                    device=data["device"],
                    confidence_threshold=data["confidence_threshold"],
                    timestamp=ts,
                )

            case "eval_batch":
                return EvalBatchEvent(
                    batch_index=data.get("batch", data.get("batch_index", 1)) - 1,
                    total_batches=data["total_batches"],
                    batch_size=data["batch_size"],
                    duration_ms=data["duration_ms"],
                    detections_found=data["detections_found"],
                    timestamp=ts,
                )

            case "eval_end":
                return EvalEndEvent(
                    session_id=data["session_id"],
                    ap_50=data["ap_50"],
                    ap_75=data["ap_75"],
                    map_50_95=data["map_50_95"],
                    precision_50=data["precision_50"],
                    recall_50=data["recall_50"],
                    total_predictions=data["total_predictions"],
                    total_ground_truths=data["total_ground_truths"],
                    duration_sec=data["duration_sec"],
                    timestamp=ts,
                )

            case "sample_detections":
                return SampleDetectionsEvent(
                    session_id=data["session_id"],
                    frame_idx=data["frame_idx"],
                    data_path=data["data_path"],
                    predictions=data.get("predictions", []),
                    ground_truth=data.get("ground_truth", []),
                    timestamp=ts,
                )

            case "worker_started":
                return WorkerStartedEvent(
                    task_type=data["task_type"],
                    session_id=data["session_id"],
                    pid=data.get("pid"),
                    timestamp=ts,
                )

            case "worker_exit" | "worker_exited":
                return WorkerExitedEvent(
                    exit_code=data.get("exit_code", 0),
                    timestamp=ts,
                )

            case _:
                raise ValueError(f"Unknown event discriminator: '{event_type}'")
