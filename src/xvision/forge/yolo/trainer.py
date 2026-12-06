from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ultralytics import YOLO

from ...core.cancellation import CancellationToken
from ...core.events import Event
from ...core.codec import (
    AppEvent,
    TrainStartEvent,
    EpochStartEvent,
    EpochEndEvent,
    StepEndEvent,
    CheckpointSavedEvent,
    TrainEndEvent,
    CancelledEvent,
)

from ..session.manager import SessionRecord

# YOLO variant -> pretrained weights (extendable; always COCO-pretrained start)
VARIANT_WEIGHTS: dict[str, str] = {
    "yolo_v8_n": "yolov8n.pt",
    "yolo_v8_s": "yolov8s.pt",
}

LOSS_KEYS = ("box_loss", "cls_loss", "dfl_loss")


@dataclass(frozen=True)
class TrainingConfig:
    # Number of epochs to run in THIS invocation (ultralytics semantics without
    # resume=True). Session-cumulative counts are derived, not passed here.
    epochs: int
    batch_size: int | None = None  # None -> ultralytics default
    learning_rate: float = 0.01
    warmup_epochs: float = 3.0
    checkpoint_interval: int = 0  # ultralytics save_period; 0 disables epochN.pt saves
    workers: int = 8
    amp: bool = True


@dataclass(frozen=True)
class TrainOutcome:
    status: Literal["completed", "cancelled"]
    epochs_completed: int  # run-local count
    resumed_from_epoch: int
    interrupted_epoch: int | None  # 0-based index of the epoch broken mid-way
    emergency_checkpoint: Path | None


class YoloTrainer:
    """Drives ultralytics training for one session run, emitting forge events.

    Facts encoded from the installed source (ultralytics 8.4.216):
    - `trainer.stop = True` in on_train_batch_end breaks between batches; the
      interrupted epoch still completes validation + save_model + on_train_end.
    - `tloss` is a dict keyed by loss names; loss_breakdown uses its keys.
    - trainer.batch_i no longer exists; the batch index is counted via
      on_train_batch_start (reset in on_train_epoch_start).
    """

    def __init__(
        self,
        session: SessionRecord,
        config: TrainingConfig,
        events: Event[AppEvent],
        device: str,
    ) -> None:
        self._session = session
        self._config = config
        self._events = events
        self._device = device

        self._resumed_from_epoch = 0
        self._batch_index = -1
        self._last_step_emit = 0.0
        self._epoch_completed_count = 0
        self._interrupted_epoch: int | None = None
        self._last_best_mtime = 0.0
        self._model: YOLO | None = None
        self._token: CancellationToken | None = None
        self._emergency: Path | None = None
        self._batch_started_at: float = 0.0

    # --- callbacks (registered on the ultralytics model) -------------------------

    def _on_train_start(self, trainer) -> None:
        self._resumed_from_epoch = self._session.checkpoint_epoch()
        self._events.emit(
            TrainStartEvent(
                session_id=self._session.metadata.session_id,
                total_epochs=self._config.epochs,
                batch_size=self._config.batch_size or 0,
                learning_rate=self._config.learning_rate,
                device=self._device,
                architecture=self._session.metadata.architecture,
                resumed_from_epoch=self._resumed_from_epoch,
            )
        )

    def _on_train_epoch_start(self, trainer) -> None:
        self._batch_index = -1
        self._events.emit(
            EpochStartEvent(
                epoch=trainer.epoch,
                total_epochs=self._config.epochs,
                total_batches=len(trainer.train_loader),
                learning_rate=self._current_lr(trainer),
            )
        )

    def _on_train_batch_start(self, trainer) -> None:
        self._batch_index += 1
        self._batch_started_at = time.monotonic()

    def _on_train_batch_end(self, trainer) -> None:
        token = self._token
        if token is not None and token.is_cancellation_requested:
            trainer.stop = True
            nb = len(trainer.train_loader)
            # Cancel at the very last batch still counts as a completed epoch.
            if self._batch_index < nb - 1:
                self._interrupted_epoch = trainer.epoch
            else:
                self._interrupted_epoch = None

        self._emit_step_end(trainer)

    def _on_train_epoch_end(self, trainer) -> None:
        # The interrupted epoch runs this callback too (verified: trainer.py:658);
        # suppress it so session-derived epoch counts stay correct.
        if self._interrupted_epoch is not None and self._interrupted_epoch == trainer.epoch:
            return
        self._epoch_completed_count += 1
        breakdown = self._loss_dict(trainer)
        avg = sum(breakdown.values()) / len(breakdown) if breakdown else 0.0
        # epoch_time is None until the trainer sets it after the first epoch ends
        duration = trainer.epoch_time if trainer.epoch_time is not None else 0.0
        self._events.emit(
            EpochEndEvent(
                epoch=trainer.epoch,
                total_epochs=self._config.epochs,
                avg_loss=float(avg),
                epoch_duration_sec=float(duration),
            )
        )

    def _on_model_save(self, trainer) -> None:
        last = trainer.wdir / "last.pt"
        best = trainer.wdir / "best.pt"
        is_best = best.is_file() and best.stat().st_mtime > self._last_best_mtime
        self._last_best_mtime = max(self._last_best_mtime, best.stat().st_mtime if best.is_file() else 0.0)

        breakdown = self._loss_dict(trainer)
        avg = sum(breakdown.values()) / len(breakdown) if breakdown else 0.0
        self._events.emit(
            CheckpointSavedEvent(
                epoch=trainer.epoch,
                path=str(last),
                loss=float(avg),
                is_best=is_best,
            )
        )

    def _on_train_end(self, trainer) -> None:
        cancelled = self._interrupted_epoch is not None or (
            self._token is not None and self._token.is_cancellation_requested
        )

        emergency: Path | None = None
        if self._interrupted_epoch is not None:
            last = trainer.wdir / "last.pt"
            if last.is_file():
                self._emergency = trainer.wdir / f"checkpoint_interrupted_epoch_{self._interrupted_epoch}.pt"
                shutil.copy2(last, self._emergency)

        if cancelled:
            self._events.emit(
                CancelledEvent(
                    session_id=self._session.metadata.session_id,
                    reason="user_stop",
                    stage="train",
                    epoch=self._interrupted_epoch,
                    emergency_checkpoint=str(self._emergency) if self._emergency else None,
                )
            )

        self._events.emit(
            TrainEndEvent(
                session_id=self._session.metadata.session_id,
                total_epochs_completed=self._epoch_completed_count,
                checkpoints=sorted(p.name for p in trainer.wdir.glob("*.pt")),
                best_loss=self._session.read_losses()[1],
                status="cancelled" if cancelled else "completed",
            )
        )

    # --- helpers ------------------------------------------------------------------

    @staticmethod
    def _loss_dict(trainer) -> dict[str, float]:
        """Normalized loss breakdown: ultralytics tloss values may be tensors."""
        tloss = getattr(trainer, "tloss", None)
        if isinstance(tloss, dict) and tloss:
            return {k: float(v) for k, v in tloss.items()}
        return {}

    @staticmethod
    def _current_lr(trainer) -> float:
        # `trainer.lr` is not a stable Ultralytics API and can be unset during
        # callbacks. The optimizer parameter groups hold the active LR.
        optimizer = getattr(trainer, "optimizer", None)
        param_groups = getattr(optimizer, "param_groups", None)
        if param_groups:
            return float(param_groups[0]["lr"])
        return 0.0

    def _emit_step_end(self, trainer) -> None:
        nb = len(trainer.train_loader)
        is_last = self._batch_index >= nb - 1
        now = time.monotonic()
        if not is_last and (now - self._last_step_emit) < 0.1:
            return  # throttle: >= 100 ms, last batch guaranteed
        self._last_step_emit = now

        breakdown = self._loss_dict(trainer)
        loss = sum(breakdown.values()) / len(breakdown) if breakdown else 0.0
        step_ms = (time.monotonic() - getattr(self, "_batch_started_at", now)) * 1000.0

        gpu_alloc = gpu_res = None
        import torch

        if torch.cuda.is_available():
            gpu_alloc = torch.cuda.memory_allocated() / (1024 * 1024)
            gpu_res = torch.cuda.memory_reserved() / (1024 * 1024)

        self._events.emit(
            StepEndEvent(
                epoch=trainer.epoch,
                total_epochs=self._config.epochs,
                batch_index=self._batch_index,
                total_batches=nb,
                loss=float(loss),
                loss_breakdown=breakdown,
                learning_rate=self._current_lr(trainer),
                step_duration_ms=step_ms,
                gpu_memory_allocated_mb=gpu_alloc,
                gpu_memory_reserved_mb=gpu_res,
            )
        )

    # --- entry point ----------------------------------------------------------------

    def train(
        self,
        weights_path: Path | str,
        data_yaml: Path | str,
        cancellation_token: CancellationToken | None = None,
    ) -> TrainOutcome:
        """Runs one training invocation. `epochs` is the run-local count."""
        self._token = cancellation_token
        self._interrupted_epoch = None
        self._epoch_completed_count = 0
        self._last_best_mtime = 0.0

        model = YOLO(str(weights_path))
        self._model = model

        callbacks = {
            "on_train_start": self._on_train_start,
            "on_train_epoch_start": self._on_train_epoch_start,
            "on_train_batch_start": self._on_train_batch_start,
            "on_train_batch_end": self._on_train_batch_end,
            "on_train_epoch_end": self._on_train_epoch_end,
            "on_model_save": self._on_model_save,
            "on_train_end": self._on_train_end,
        }
        for name, fn in callbacks.items():
            model.add_callback(name, fn)

        run_kwargs: dict = {
            "data": str(data_yaml),
            "epochs": self._config.epochs,
            "imgsz": 640,
            "lr0": self._config.learning_rate,
            "warmup_epochs": self._config.warmup_epochs,
            "workers": self._config.workers,
            "amp": self._config.amp,
            "device": self._device,
            "project": str(self._session.checkpoints_dir),
            "name": "yolo",
            "exist_ok": True,
            "verbose": False,
            "save_period": self._config.checkpoint_interval,
        }
        if self._config.batch_size is not None:
            run_kwargs["batch"] = self._config.batch_size

        model.train(**run_kwargs)

        return TrainOutcome(
            status="cancelled" if self._interrupted_epoch is not None else "completed",
            epochs_completed=self._epoch_completed_count,
            resumed_from_epoch=self._resumed_from_epoch,
            interrupted_epoch=self._interrupted_epoch,
            emergency_checkpoint=self._emergency,
        )
