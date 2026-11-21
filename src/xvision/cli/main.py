"""xvision CLI — client 1: single entrypoint. `serve` spawns the web server.

Thin wrapper over the xvision library (forge pipelines, session manager,
export). Control flow lives here: SIGINT → cancellation token, events →
console/JSON lines, exit codes.
"""
from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from typing import Callable, Optional

import typer

from xvision.core.cancellation import CancellationTokenSource
from xvision.core.codec import (
    AppEvent,
    EventCodec,
    StageStartEvent,
    StageEndEvent,
    TrainStartEvent,
    EpochStartEvent,
    StepEndEvent,
    EpochEndEvent,
    CheckpointSavedEvent,
    EvalStartEvent,
    EvalBatchEvent,
    EvalEndEvent,
    SampleDetectionsEvent,
    CancelledEvent,
    ErrorEvent,
    TrainEndEvent,
)
from xvision.core.events import Event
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
from xvision.forge.session import SessionManager
from xvision.forge.yolo.trainer import VARIANT_WEIGHTS

app = typer.Typer(no_args_is_help=True, help="xvision — YOLO forge + live inference")

session_app = typer.Typer(no_args_is_help=True, help="Manage training sessions")
app.add_typer(session_app, name="session")


def _base_dir() -> Path:
    """Sessions root = current working directory (same as old xvisor contract)."""
    return Path.cwd()


def _resolve_architecture(value: str) -> str:
    if value not in VARIANT_WEIGHTS:
        raise typer.BadParameter(
            f"Unknown architecture '{value}'. Supported: {', '.join(sorted(VARIANT_WEIGHTS))}"
        )
    return value


def _on_event(json_mode: bool) -> Callable[[AppEvent], None]:
    """Event sink: JSON lines for IPC, short console lines otherwise."""
    if json_mode:
        def json_sink(ev: AppEvent) -> None:
            print(json.dumps(EventCodec.serialize(ev)), flush=True)

        return json_sink

    def console_sink(ev: AppEvent) -> None:
        match ev:
            case StageStartEvent(stage=stage, description=desc):
                print(f"[{stage}] {desc}", flush=True)
            case StageEndEvent(stage=stage, description=desc, duration_ms=dur):
                print(f"[{stage}] done in {dur / 1000:.1f}s — {desc}", flush=True)
            case TrainStartEvent(total_epochs=e, resumed_from_epoch=r):
                print(f"Training: {e} epoch(s) this run (weights at epoch {r})", flush=True)
            case EpochStartEvent(epoch=ep, total_epochs=tot):
                print(f"Epoch {ep + 1}/{tot}", flush=True)
            case StepEndEvent(batch=b, total_batches=tb, loss=loss):
                print(f"  batch {b}/{tb}  loss={loss:.4f}", flush=True)
            case EpochEndEvent(epoch=ep, total_epochs=tot, avg_loss=loss, epoch_duration_sec=dur):
                print(f"  epoch {ep + 1}/{tot} done in {dur:.1f}s, avg_loss={loss:.4f}", flush=True)
            case CheckpointSavedEvent(path=path, is_best=best):
                tag = " (best)" if best else ""
                print(f"  checkpoint saved: {Path(path).name}{tag}", flush=True)
            case EvalStartEvent(total_samples=ts, confidence_threshold=conf):
                print(f"Evaluating {ts} samples @ conf={conf}", flush=True)
            case EvalBatchEvent(batch=b, total_batches=tb, detections_found=df):
                print(f"  batch {b}/{tb}  detections={df}", flush=True)
            case EvalEndEvent(ap_50=a, map_50_95=m, total_predictions=tp, total_ground_truths=tg):
                print(f"  ap50={a:.4f} map50_95={m:.4f}  preds={tp} gts={tg}", flush=True)
            case SampleDetectionsEvent(frame_idx=f_idx):
                print(f"  sample: frame {f_idx}", flush=True)
            case CancelledEvent(reason=r):
                print(f"Cancelled: {r}", flush=True)
            case ErrorEvent(message=msg, error_type=et):
                print(f"ERROR [{et}]: {msg}", flush=True)
            case TrainEndEvent(status=st, total_epochs_completed=e):
                print(f"Training finished: {st}, {e} epoch(s) completed", flush=True)
            case _:
                print(f"event: {type(ev).__name__}", flush=True)

    return console_sink


def _install_sigint_handler(cts: CancellationTokenSource[str]) -> None:
    def handler(signum, frame) -> None:
        cts.cancel("SIGINT")

    signal.signal(signal.SIGINT, handler)


# --- session ------------------------------------------------------------------


@session_app.command("create")
def session_create(
    name: str = typer.Option(..., help="Human-readable session name"),
    arch: str = typer.Option("yolo_v8_n", "--arch", help="YOLO variant"),
) -> None:
    manager = SessionManager(_base_dir())
    record = manager.create(name=name, architecture=_resolve_architecture(arch))
    print(f"Session created: {record.metadata.session_id} ({name}, {arch})")


@session_app.command("list")
def session_list() -> None:
    manager = SessionManager(_base_dir())
    records = manager.list()
    if not records:
        print("No sessions.")
        return
    for rec in records:
        last_loss, _ = rec.read_losses()
        print(
            f"{rec.metadata.session_id}  {rec.metadata.name:<24} "
            f"{rec.metadata.architecture}  last_loss={last_loss}"
        )


# --- training / evaluation -------------------------------------------------------


@app.command()
def train(
    session: str = typer.Option(..., "--session", help="Session id"),
    data: Path = typer.Option(..., "--data", help="Media source: image dir / video / zip"),
    annotations: Path = typer.Option(..., "--annotations", help="COCO json / MOT txt"),
    epochs: int = typer.Option(5, "--epochs", help="Epochs for THIS run"),
    batch_size: Optional[int] = typer.Option(None, "--batch-size"),
    lr: float = typer.Option(0.01, "--lr"),
    resume: bool = typer.Option(False, "--resume", help="Continue from the session's latest checkpoint"),
    json_mode: bool = typer.Option(False, "--json", help="Emit codec event lines for IPC"),
) -> None:
    """Runs one training job synchronously (SIGINT cancels gracefully, exit code 130)."""
    manager = SessionManager(_base_dir())
    record = manager.get(session)

    cts = CancellationTokenSource[str]()
    _install_sigint_handler(cts)

    bus = Event[AppEvent]()
    bus += _on_event(json_mode)

    run_training_pipeline(
        config=TrainingPipelineConfig(
            session_id=session,
            session_base_dir=_base_dir(),
            data_path=data,
            annotations_path=annotations,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            resume=resume,
        ),
        event_channel=bus,
        cancellation_token=cts.token,
    )

    if not json_mode:
        print(f"Latest checkpoint: {record.latest_checkpoint()}")


@app.command()
def test(
    session: str = typer.Option(..., "--session"),
    data: Path = typer.Option(..., "--data"),
    annotations: Path = typer.Option(..., "--annotations"),
    batch_size: int = typer.Option(4, "--batch-size"),
    conf: float = typer.Option(0.25, "--conf"),
    json_mode: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluates the session's latest checkpoint against a dataset."""
    manager = SessionManager(_base_dir())
    manager.get(session)

    cts = CancellationTokenSource[str]()
    _install_sigint_handler(cts)

    bus = Event[AppEvent]()
    bus += _on_event(json_mode)

    metrics = run_evaluation_pipeline(
        config=EvaluationPipelineConfig(
            session_id=session,
            session_base_dir=_base_dir(),
            data_path=data,
            annotations_path=annotations,
            batch_size=batch_size,
            confidence_threshold=conf,
        ),
        event_channel=bus,
        cancellation_token=cts.token,
    )

    if not json_mode:
        print(
            f"ap50={metrics.ap50:.4f} ap75={metrics.ap75:.4f} map50_95={metrics.map50_95:.4f} "
            f"precision={metrics.precision:.4f} recall={metrics.recall:.4f} "
            f"(predictions={metrics.total_predictions}, ground_truths={metrics.total_ground_truth})"
        )


# --- export -----------------------------------------------------------------------


@app.command()
def export(
    session: str = typer.Option(..., "--session"),
    out: Path = typer.Option(Path.cwd() / "exports", "-o", "--out", help="Output directory"),
    reid: bool = typer.Option(False, "--reid", help="Also export the pretrained ReID encoder"),
) -> None:
    """Exports the session's trained detector (and optionally the default ReID encoder)."""
    manager = SessionManager(_base_dir())
    record = manager.get(session)

    weights = record.latest_checkpoint()
    if weights is None:
        raise typer.BadParameter(f"Session '{session}' has no checkpoints to export")

    out.mkdir(parents=True, exist_ok=True)
    detector_path = export_yolo_detector(weights, out / DEFAULT_DETECTOR_NAME)
    print(f"Detector: {detector_path}")

    if reid:
        reid_path = export_reid(out / DEFAULT_REID_NAME)
        print(f"ReID:     {reid_path}")


# --- serve (client 2: web server spawned by the CLI) ---------------------------------


@app.command()
def dashboard(
    port: int = typer.Option(8000, "--port"),
    host: str = typer.Option("127.0.0.1", "--host"),
) -> None:
    """Starts the web dashboard (backend + static frontend)."""
    from xvision.web.app import run_server

    run_server(host=host, port=port)


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
