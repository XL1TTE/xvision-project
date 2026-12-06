from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ...core.cancellation import CancellationToken
from ...core.codec import AppEvent
from ...core.events import Event
from ..data import load_dataset
from ..session.manager import SessionManager, SessionRecord
from ..yolo.dataset_bridge import prepare_yolo_dataset
from ..yolo.trainer import YoloTrainer, TrainingConfig, VARIANT_WEIGHTS


@dataclass(frozen=True)
class TrainingPipelineConfig:
    session_id: str
    session_base_dir: Path  # project root used to reconstruct SessionManager in the worker
    data_path: Path         # uploaded media (video/zip/image dir)
    annotations_path: Path  # uploaded COCO json / MOT txt
    epochs: int = 5         # additional epochs for THIS run
    batch_size: int | None = None
    learning_rate: float = 0.01
    workers: int = 2
    resume: bool = False    # load latest checkpoint from the session instead of variant weights


def run_training_pipeline(
    config: TrainingPipelineConfig,
    event_channel: Optional[Event[AppEvent]] = None,
    cancellation_token: Optional[CancellationToken] = None,
) -> SessionRecord:
    """Executes the training workflow: ingest -> YOLO bridge -> train in the session."""
    events = event_channel

    manager = SessionManager(config.session_base_dir)
    session = manager.get(config.session_id)

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    token = cancellation_token

    # 1. Dataset loading stage
    if events:
        _stage_start(events, "dataset_loading",
                     f"Loading dataset from '{config.data_path.name}'",
                     data_path=str(config.data_path),
                     annotations_path=str(config.annotations_path))
    t0 = time.perf_counter()
    dataset = load_dataset(config.data_path, config.annotations_path)
    _stage_end(events, "dataset_loading", f"Dataset loaded with {len(dataset)} frames",
               (time.perf_counter() - t0) * 1000, total_frames=len(dataset))

    # 2. YOLO dataset bridge stage
    prepared_dir = session.session_dir / "dataset"
    if events:
        _stage_start(events, "dataset_preparing",
                     "Converting annotations to YOLO format",
                     output_dir=str(prepared_dir))
    t1 = time.perf_counter()
    def on_prepare_progress(done: int, total: int) -> None:
        if events and (done % 25 == 0 or done == total):
            _stage_start(events, "dataset_preparing",
                         f"Converting annotations to YOLO format ({done}/{total} frames)",
                         progress_done=done, progress_total=total)

    bridge = prepare_yolo_dataset(dataset, prepared_dir, progress=on_prepare_progress)
    _stage_end(events, "dataset_preparing", f"YOLO dataset prepared: {bridge['total_frames']} frames",
               (time.perf_counter() - t1) * 1000,
               train_frames=bridge["train_frames"], val_frames=bridge["val_frames"])

    # 3. Model init stage
    if events:
        _stage_start(events, "model_init",
                     f"Preparing {session.metadata.architecture} weights on {device}",
                     architecture=session.metadata.architecture, device=device)
    t2 = time.perf_counter()
    weights: Path | str
    latest = session.latest_checkpoint() if config.resume else None
    if config.resume and latest is None:
        raise FileNotFoundError(
            f"No checkpoint found to resume in session '{config.session_id}'"
        )
    weights = latest if latest is not None else VARIANT_WEIGHTS[session.metadata.architecture]
    _stage_end(events, "model_init", f"Weights: {Path(weights).name if isinstance(weights, Path) else weights}",
               (time.perf_counter() - t2) * 1000, weights=str(weights))

    # 4. Training stage (YoloTrainer emits train/epoch/step/checkpoint/cancel/end events)
    learning_rate = min(config.learning_rate, 0.001) if config.resume else config.learning_rate
    trainer = YoloTrainer(
        session=session,
        config=TrainingConfig(
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=learning_rate,
            # A checkpoint continuation starts a fresh optimizer; use a short
            # warmup so a short fine-tuning run does not spend most epochs ramping.
            warmup_epochs=1.0 if config.resume else 3.0,
            workers=config.workers,
        ),
        events=events or _noop_events(),
        device=device,
    )
    outcome = trainer.train(weights, bridge["data_yaml"], cancellation_token=token)

    return session


# --- stage helpers ---------------------------------------------------------------


def _stage_start(events: Event, stage: str, description: str, **metadata) -> None:
    from ...core.codec import StageStartEvent

    events.emit(StageStartEvent(stage=stage, description=description, metadata=metadata))


def _stage_end(events: Event, stage: str, description: str, duration_ms: float, **metadata) -> None:
    from ...core.codec import StageEndEvent

    events.emit(StageEndEvent(stage=stage, description=description, duration_ms=duration_ms, metadata=metadata))


def _noop_events() -> Event:
    return Event()
