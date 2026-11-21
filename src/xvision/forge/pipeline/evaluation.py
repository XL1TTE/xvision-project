from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ...core.cancellation import CancellationToken
from ...core.codec import (
    AppEvent,
    StageStartEvent,
    StageEndEvent,
)
from ...core.events import Event
from ..data import load_dataset
from ..session.manager import SessionManager
from ..yolo.dataset_bridge import prepare_yolo_dataset
from ..yolo.evaluator import (
    EvaluationConfig,
    EvaluationMetrics,
    SampleStream,
    YoloEvaluator,
)

@dataclass(frozen=True)
class EvaluationPipelineConfig:
    session_id: str
    session_base_dir: Path
    data_path: Path
    annotations_path: Path
    batch_size: int = 4
    confidence_threshold: float = 0.25


def run_evaluation_pipeline(
    config: EvaluationPipelineConfig,
    event_channel: Optional[Event[AppEvent]] = None,
    cancellation_token: Optional[CancellationToken] = None,
    sampler: SampleStream | None = None,
) -> EvaluationMetrics:
    """Executes the evaluation workflow: ingest -> YOLO bridge -> evaluate latest checkpoint."""
    events = event_channel

    manager = SessionManager(config.session_base_dir)
    session = manager.get(config.session_id)

    latest = session.latest_checkpoint()
    if latest is None:
        raise FileNotFoundError(f"No checkpoint to evaluate in session '{config.session_id}'")

    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # 1. Dataset loading
    if events:
        events.emit(StageStartEvent(
            stage="dataset_loading",
            description=f"Loading dataset from '{config.data_path.name}'",
            metadata={"data_path": str(config.data_path), "annotations_path": str(config.annotations_path)},
        ))
    t0 = time.perf_counter()
    dataset = load_dataset(config.data_path, config.annotations_path)
    if events:
        events.emit(StageEndEvent(
            stage="dataset_loading",
            description=f"Dataset loaded with {len(dataset)} frames",
            duration_ms=(time.perf_counter() - t0) * 1000,
            metadata={"total_frames": len(dataset)},
        ))

    # 2. Bridge to YOLO layout (reuses the same prepared dir as training)
    prepared_dir = session.session_dir / "dataset"
    if events:
        events.emit(StageStartEvent(
            stage="dataset_preparing",
            description="Converting annotations to YOLO format",
            metadata={"output_dir": str(prepared_dir)},
        ))
    t1 = time.perf_counter()
    def on_prepare_progress(done: int, total: int) -> None:
        if events and (done % 25 == 0 or done == total):
            events.emit(StageStartEvent(
                stage="dataset_preparing",
                description=f"Converting annotations to YOLO format ({done}/{total} frames)",
                metadata={"progress_done": done, "progress_total": total},
            ))

    bridge = prepare_yolo_dataset(dataset, prepared_dir, progress=on_prepare_progress)
    if events:
        events.emit(StageEndEvent(
            stage="dataset_preparing",
            description=f"YOLO dataset prepared: {bridge['total_frames']} frames",
            duration_ms=(time.perf_counter() - t1) * 1000,
            metadata={"train_frames": bridge["train_frames"], "val_frames": bridge["val_frames"]},
        ))

    split = "val" if (prepared_dir / "images" / "val").is_dir() else "train"

    # 3. Evaluation (evaluator emits EvalStart/Batch/End; sampler emits samples)
    if sampler is None and events is not None:
        from ...core.codec import SampleDetectionsEvent

        def sample_sink(ds) -> None:
            events.emit(SampleDetectionsEvent(
                session_id=config.session_id,
                frame_idx=ds.frame_idx,
                # the inspector re-opens the ORIGINAL media source (video/zip/dir),
                # not the converted YOLO image — frame_idx is the original index
                data_path=str(config.data_path),
                predictions=[{"box": b, "score": s} for b, s in zip(ds.pred_boxes, ds.pred_scores)],
                ground_truth=[{"box": b} for b in ds.gt_boxes],
            ))

        sampler = SampleStream(sink=sample_sink)

    evaluator = YoloEvaluator(
        events=events or Event(),
        config=EvaluationConfig(
            batch_size=config.batch_size,
            confidence_threshold=config.confidence_threshold,
        ),
        device=device,
        sampler=sampler,
    )
    return evaluator.evaluate(latest, prepared_dir, split=split, cancellation_token=cancellation_token)
