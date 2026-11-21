import pytest

from xvision.core.codec import (
    EventCodec,
    StageStartEvent,
    TrainStartEvent,
    StepEndEvent,
    EpochEndEvent,
    EvalEndEvent,
    SampleDetectionsEvent,
    CancelledEvent,
    WorkerExitedEvent,
)


def test_step_end_roundtrip():
    step_ev = StepEndEvent(
        epoch=0,
        total_epochs=5,
        batch_index=2,
        total_batches=10,
        loss=0.34567,
        loss_breakdown={"box_loss": 0.2, "cls_loss": 0.14567, "dfl_loss": 0.0},
        learning_rate=0.001,
        step_duration_ms=45.2,
        gpu_memory_allocated_mb=612.45,
        gpu_memory_reserved_mb=2345.67,
    )
    dict_repr = EventCodec.serialize(step_ev)
    assert dict_repr["type"] == "step_end"
    assert dict_repr["epoch"] == 1          # 0-based -> +1 on wire
    assert dict_repr["batch"] == 3
    assert dict_repr["loss"] == 0.3457      # 4dp
    assert dict_repr["loss_breakdown"]["cls_loss"] == 0.1457
    assert dict_repr["gpu_memory_allocated_mb"] == 612.45

    restored = EventCodec.deserialize(dict_repr)
    assert restored.epoch == 0
    assert restored.batch_index == 2
    assert restored.loss == 0.3457
    assert restored.gpu_memory_allocated_mb == 612.45


def test_epoch_end_roundtrip():
    ev = EpochEndEvent(epoch=9, total_epochs=10, avg_loss=0.123456, epoch_duration_sec=61.234)
    wire = EventCodec.serialize(ev)
    assert wire["epoch"] == 10
    assert wire["avg_loss"] == 0.1235
    assert wire["duration_sec"] == 61.23
    restored = EventCodec.deserialize(wire)
    assert restored.epoch == 9
    assert restored.avg_loss == 0.1235


def test_train_start_roundtrip():
    ev = TrainStartEvent(
        session_id="s1",
        total_epochs=5,
        batch_size=8,
        learning_rate=0.01,
        device="cuda:0",
        architecture="yolo_v8_n",
        resumed_from_epoch=3,
    )
    wire = EventCodec.serialize(ev)
    restored = EventCodec.deserialize(wire)
    assert restored == ev


def test_cancelled_epoch_batch_one_based_on_wire():
    ev = CancelledEvent(session_id="s", reason="stop", stage="train", epoch=4, batch_index=9)
    wire = EventCodec.serialize(ev)
    assert wire["epoch"] == 5
    assert wire["batch"] == 10
    restored = EventCodec.deserialize(wire)
    assert restored.epoch == 4
    assert restored.batch_index == 9


def test_dual_discriminator_deserialize():
    ev = StageStartEvent(stage="dataset_loading", description="Loading dataset")
    wire = EventCodec.serialize(ev)
    assert wire["type"] == "stage_start"
    # The "event" discriminator also resolves (sample_detections shape keeps both).
    sample = SampleDetectionsEvent(session_id="s", frame_idx=0, data_path="d", predictions=[], ground_truth=[])
    sample_wire = EventCodec.serialize(sample)
    assert sample_wire["type"] == "sample_detections"
    assert sample_wire["event"] == "sample_detections"
    assert EventCodec.deserialize(sample_wire).frame_idx == 0
    assert EventCodec.deserialize(wire).stage == "dataset_loading"


def test_eval_end_roundtrip():
    ev = EvalEndEvent(
        session_id="s",
        ap_50=0.76543,
        ap_75=0.5,
        map_50_95=0.6,
        precision_50=0.8,
        recall_50=0.55,
        total_predictions=100,
        total_ground_truths=95,
        duration_sec=12.345,
    )
    wire = EventCodec.serialize(ev)
    assert wire["ap_50"] == 0.7654
    assert wire["duration_sec"] == 12.35
    restored = EventCodec.deserialize(wire)
    assert restored.total_predictions == 100


def test_worker_exit_roundtrip():
    ev = WorkerExitedEvent(exit_code=130)
    wire = EventCodec.serialize(ev)
    assert wire["type"] == "worker_exit"
    assert EventCodec.deserialize(wire).exit_code == 130


def test_unknown_discriminator_raises():
    with pytest.raises(ValueError):
        EventCodec.deserialize({"type": "bogus_event"})
    with pytest.raises(TypeError):
        EventCodec.serialize(object())  # type: ignore[arg-type]
