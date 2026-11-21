import time
from pathlib import Path

from PIL import Image
import torch

from xvision.core.codec import SampleDetectionsEvent
from xvision.core.events import Event
from xvision.forge.yolo.evaluator import (
    DetectionSample,
    EvaluationConfig,
    SamplePolicy,
    SampleStream,
    YoloEvaluator,
)


def test_sample_stream_throttles(tmp_path: Path):
    received: list[DetectionSample] = []
    stream = SampleStream(sink=received.append, policy=SamplePolicy(max_samples=8, interval_sec=0.1))

    def sample(i: int) -> DetectionSample:
        return DetectionSample(image_path=tmp_path / f"frame_{i:06d}.jpg", frame_idx=i,
                               pred_boxes=[], pred_scores=[], gt_boxes=[])

    stream.offer(sample(0))
    stream.offer(sample(1))  # inside interval -> dropped
    time.sleep(0.11)
    stream.offer(sample(2))  # accepted
    stream.offer(sample(3))  # dropped

    assert [s.frame_idx for s in received] == [0, 2]


def test_sample_stream_respects_max(tmp_path: Path):
    received: list[DetectionSample] = []
    stream = SampleStream(sink=received.append, policy=SamplePolicy(max_samples=2, interval_sec=0.0))

    for i in range(5):
        stream.offer(DetectionSample(image_path=tmp_path / f"frame_{i:06d}.jpg", frame_idx=i,
                                     pred_boxes=[], pred_scores=[], gt_boxes=[]))
    assert len(received) == 2


def test_evaluator_without_sampler_emits_no_samples(tmp_path: Path):
    """Evaluator stays pure: no sampler -> no sample events, metrics still computed."""
    from xvision.forge.data.types import (
        FrameProvider,
        TrackingDataset,
        FrameAnnotation,
        ObjectAnnotation,
        BoundingBox,
    )
    from xvision.forge.yolo.dataset_bridge import prepare_yolo_dataset

    frames = []
    annotations = {}
    for i in range(10):
        img = Image.new("RGB", (64, 64), (40, 160, 60)) if i == 0 else None
        if img is None:
            img = Image.new("RGB", (64, 64), (30, 30, 30))
        frames.append(img)
        annotations[i] = FrameAnnotation(
            frame_index=i,
            objects=(ObjectAnnotation(box=BoundingBox(x1=10, y1=10, x2=50, y2=50)),),
        )
    ds = TrackingDataset(frame_provider=FrameProvider(total_frames=10, get_frame=lambda i: frames[i]),
                         annotations=annotations)
    bridge = prepare_yolo_dataset(ds, tmp_path / "ds")

    events: list = []
    bus: Event = Event()
    bus += events.append

    weights = Path(r"C:\Users\xl1tte\AppData\Local\Temp\opencode\yolo_verify\smoke\yolov8n.pt")
    if not weights.is_file():
        weights = Path(r"C:\Users\xl1tte\AppData\Local\Temp\opencode\yolo_verify\yolov8n.pt")
    evaluator = YoloEvaluator(bus, EvaluationConfig(batch_size=4, confidence_threshold=0.01),
                              device="cpu")  # sampler=None
    metrics = evaluator.evaluate(weights, tmp_path / "ds")

    assert metrics.total_ground_truth > 0
    assert not any(type(e).__name__ == "SampleDetectionsEvent" for e in events)
    assert any(type(e).__name__ == "EvalEndEvent" for e in events)
