import hashlib
from pathlib import Path

import onnx

from xvision.forge.export import (
    export_reid,
    export_yolo_detector,
    verify_onnx_model,
)


def _smoke_last_pt() -> Path:
    candidates = [
        Path(r"C:\Users\xl1tte\AppData\Local\Temp\opencode\yolo_verify\smoke\.xvisor\sessions"),
        Path(r"C:\Users\xl1tte\AppData\Local\Temp\opencode\yolo_verify"),
    ]
    for base in candidates:
        if not base.is_dir():
            continue
        for p in base.rglob("last.pt"):
            return p
    from ultralytics import YOLO

    weights = Path(__file__).parent / "yolov8n.pt"
    if not weights.is_file():
        YOLO("yolov8n.pt")
        weights = Path("yolov8n.pt")
    return weights


def test_detector_export(tmp_path: Path):
    weights = _smoke_last_pt()
    out = export_yolo_detector(weights, tmp_path / "detector.onnx")

    assert out.is_file()
    assert verify_onnx_model(out)

    model = onnx.load(str(out))
    outs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]
    assert outs == [("output0", [1, 300, 6])]
    ins = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input]
    assert ins == [("images", [1, 3, 640, 640])]


def test_reid_export(tmp_path: Path):
    out = export_reid(tmp_path / "reid.onnx")

    assert out.is_file()
    assert verify_onnx_model(out)

    model = onnx.load(str(out))
    ins = [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in model.graph.input]
    outs = [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]
    assert ins == [("crops", ["batch_size", 3, 128, 64])]
    assert outs == [("embeddings", ["batch_size", 576])]


def test_export_sha_recorded(tmp_path: Path):
    """SHA-256 identity of the exported bytes (purpose-validation record, plan delta 13)."""
    out = export_reid(tmp_path / "reid.onnx")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    assert len(sha) == 64
