from __future__ import annotations

import shutil
import warnings
from pathlib import Path

import torch

from onnx import load as onnx_load, checker
from ultralytics import YOLO

from .reid import ReIDModel


# Ultralytics' Detect head branches on a tensor during tracing
# (nn/modules/head.py: "if self.dynamic or self.shape != shape"). For a static
# export (dynamic=False) baking that constant is the intended graph, so the
# tracer's warning is noise by construction. Suppressed here at the export
# boundary only — never globally.
def _export_model(model: YOLO, **kwargs):
    import torch.jit

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        return model.export(**kwargs)

DEFAULT_DETECTOR_NAME = "human_detector.onnx"
DEFAULT_REID_NAME = "person_reid.onnx"


def _patch_onnxruntime_variants() -> None:
    """Teaches Ultralytics' requirement check about onnxruntime-directml.

    The exporter resolves requirements by distribution name (ultralytics
    PR #24611). The installed build's ONNXRUNTIME_BUILDS candidate tuple lists
    qnn/vitisai/windowsml but not the DirectML distribution, so exporting with
    onnxruntime-directml installed triggers AutoUpdate of stock onnxruntime —
    overwriting the DirectML build and silently demoting live inference to
    CPUExecutionProvider. Adding DirectML as a candidate (first, so it is the
    fallback install target) keeps the specialized build intact.
    """
    import ultralytics.engine.exporter as _exporter

    builds = _exporter.ONNXRUNTIME_BUILDS
    if "onnxruntime-directml" not in builds:
        _exporter.ONNXRUNTIME_BUILDS = ("onnxruntime-directml", *builds)


def verify_onnx_model(onnx_path: Path) -> bool:
    """Validates the structure and graph integrity of an exported ONNX file."""
    try:
        model = onnx_load(str(onnx_path))
        checker.check_model(model)
        return True
    except ImportError:
        # If onnx package is not installed, degrade to file-exists check
        return onnx_path.exists() and onnx_path.stat().st_size > 0


def export_yolo_detector(
    weights_path: Path | str,
    output_path: Path | str,
    imgsz: int = 640,
) -> Path:
    """Exports a trained YOLO checkpoint to ONNX with baked-in NMS.

    Graph contract (verified 2026-11-20, ultralytics 8.4.216):
        input  images [1, 3, 640, 640] float32, RGB, 0-1
        output output0 [1, 300, 6] rows [x1, y1, x2, y2, score, cls], letterboxed coords.
    `simplify` stays False (onnxslim/sympy conflict — see plan "Verified API facts").
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    _patch_onnxruntime_variants()
    model = YOLO(str(weights_path))
    exported = _export_model(
        model,
        format="onnx",
        imgsz=imgsz,
        opset=12,
        dynamic=False,
        nms=True,
        device="cpu",
    )
    exported_path = Path(exported)

    if exported_path != output_path:
        shutil.move(str(exported_path), output_path)

    if not verify_onnx_model(output_path):
        raise ValueError(f"Exported detector failed ONNX verification: '{output_path}'")
    return output_path


def export_reid(output_path: Path | str, opset_version: int = 14) -> Path:
    """Exports a fresh torchvision-pretrained ReID encoder to ONNX.

    Graph contract:
        input  crops [batch, 3, 128, 64] float32 (dynamic batch)
        output embeddings [batch, 576] L2-normalized
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = ReIDModel(pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 128, 64, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["crops"],
        output_names=["embeddings"],
        dynamic_axes={
            "crops": {0: "batch_size"},
            "embeddings": {0: "batch_size"},
        },
    )

    if not verify_onnx_model(output_path):
        raise ValueError(f"Exported ReID encoder failed ONNX verification: '{output_path}'")
    return output_path
