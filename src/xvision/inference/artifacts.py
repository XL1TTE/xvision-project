"""Artifact intake: purpose validation of ONNX files (no manifests, no metadata keys).

An artifact proves itself behaviorally:
- structural: onnx.checker with shape inference;
- declared contract: input/output names, types, static shapes read from the graph;
- behavioral: one dummy forward in the ORT session — finite outputs, consistent dims.

Every accepted artifact gets its SHA-256 recorded so "which exact bytes passed"
stays answerable. Role criteria:
- detector: static rank-4 3-channel input (any HxW); output either [1, N, 6]
  (NMS-baked rows [x1, y1, x2, y2, score, cls], letterboxed coords) or
  [1, 4+nc, K] raw head (decoder + NMS on our side);
- embedder: static rank-4 [batch, 3, H, W] input; rank-2 output with dim >= 64.
"""
from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import onnx

Role = Literal["detect", "embed"]
OutputKind = Literal["nms_dets", "yolo_raw", "embeddings"]

# [1, N, 6] end2end layout column count and raw-head minimum anchor count
_NMS_ROW_WIDTH = 6
_MIN_RAW_ANCHORS = 1000
_MIN_EMBEDDING_DIM = 64
_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024 * 1024


class ArtifactRejected(Exception):
    """Raised when an ONNX file fails its role criteria; names the failed criterion."""


@dataclass(frozen=True)
class DetectorContract:
    path: Path
    sha256: str
    input_name: str
    imgsz: int  # square letterbox target (H == W)
    output_kind: OutputKind
    person_class: int
    session: ort.InferenceSession


@dataclass(frozen=True)
class EmbedderContract:
    path: Path
    sha256: str
    input_name: str
    height: int
    width: int
    embedding_dim: int
    session: ort.InferenceSession


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_artifact_size(path: Path) -> None:
    try:
        size = path.stat().st_size
    except OSError as err:
        raise ArtifactRejected(f"artifact: cannot stat '{path.name}': {err}") from err
    if size <= 0 or size > _MAX_ARTIFACT_BYTES:
        raise ArtifactRejected(
            f"artifact: file size must be between 1 byte and {_MAX_ARTIFACT_BYTES} bytes"
        )


def _create_session(path: Path) -> ort.InferenceSession:
    import onnxruntime as ort

    preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    available = ort.get_available_providers()
    chosen = [p for p in preferred if p in available]
    return ort.InferenceSession(str(path), providers=chosen)


def _static_dims(shape: list[int | str]) -> list[int] | None:
    """Returns dims only when every entry is a concrete int; None otherwise."""
    if any(not isinstance(d, int) for d in shape):
        return None
    return [int(d) for d in shape]


def _read_class_names(model: onnx.ModelProto) -> dict[int, str] | None:
    """Ultralytics exports carry `names` in metadata: "{'0': 'person', ...}"."""
    for prop in model.metadata_props:
        if prop.key == "names":
            try:
                raw = ast.literal_eval(prop.value)
                return {int(k): str(v) for k, v in raw.items()}
            except Exception:
                return None
    return None


def _resolve_person_class(
    model: onnx.ModelProto,
    num_classes: int,
    role_label: str,
) -> int:
    if num_classes == 1:
        return 0
    names = _read_class_names(model)
    if names is None:
        raise ArtifactRejected(
            f"{role_label}: graph has {num_classes} classes but no class-name metadata "
            f"(ultralytics 'names'); cannot determine the person class."
        )
    for idx, name in names.items():
        if name.strip().lower() == "person":
            return idx
    raise ArtifactRejected(f"{role_label}: class names found but none is 'person': {names}")


def _run_dummy(session: ort.InferenceSession, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
    outputs = session.run(None, feed)
    for out in outputs:
        if out.size and not np.isfinite(out).all():
            raise ArtifactRejected("dummy forward produced non-finite outputs")
    return outputs


def validate_detector(path: Path) -> DetectorContract:
    """Validates an ONNX file against the detector role criteria."""
    try:
        _check_artifact_size(path)
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
    except Exception as err:
        raise ArtifactRejected(f"detector: invalid ONNX file '{path.name}': {err}") from err

    if len(model.graph.input) != 1:
        raise ArtifactRejected(f"detector: expected exactly one graph input, got {len(model.graph.input)}")

    inp = model.graph.input[0]
    input_name = inp.name
    if inp.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ArtifactRejected("detector: input tensor must use float32")
    inp_dims = _static_dims([d.dim_value for d in inp.type.tensor_type.shape.dim])
    if inp_dims is None or len(inp_dims) != 4 or inp_dims[1] != 3:
        raise ArtifactRejected(
            f"detector: input must be static rank-4 with 3 channels [1, 3, H, W]; got {inp_dims}"
        )
    if inp_dims[0] != 1 or inp_dims[2] != inp_dims[3]:
        raise ArtifactRejected(
            f"detector: input must be batch-1 with square spatial dims; got {inp_dims}"
        )
    if any(dim <= 0 for dim in inp_dims):
        raise ArtifactRejected(f"detector: input dimensions must be positive; got {inp_dims}")
    imgsz = inp_dims[2]

    out_infos = model.graph.output
    if len(out_infos) != 1:
        raise ArtifactRejected(f"detector: expected exactly one graph output, got {len(out_infos)}")
    if out_infos[0].type.tensor_type.elem_type not in (
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT16,
    ):
        raise ArtifactRejected("detector: output tensor must use float32 or float16")
    out_dims = _static_dims([d.dim_value for d in out_infos[0].type.tensor_type.shape.dim])
    if out_dims is None or len(out_dims) != 3:
        raise ArtifactRejected(f"detector: output must be static rank-3; got {out_dims}")

    batch, dim1, dim2 = out_dims
    if batch != 1:
        raise ArtifactRejected(f"detector: output batch must be 1; got {batch}")

    if dim2 == _NMS_ROW_WIDTH:
        output_kind: OutputKind = "nms_dets"
        num_classes = 1  # end2end layout: class is a column value, not a head dim
    elif dim1 > 4 and dim2 >= _MIN_RAW_ANCHORS:
        output_kind = "yolo_raw"
        num_classes = dim1 - 4
    else:
        raise ArtifactRejected(
            f"detector: unsupported output shape {out_dims}; expected [1, N, 6] "
            f"(NMS-baked) or [1, 4+nc, >= {_MIN_RAW_ANCHORS}] (raw head)"
        )

    person_class = _resolve_person_class(model, num_classes, "detector")

    session = _create_session(path)
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = _run_dummy(session, {input_name: dummy})
    out_shape = tuple(outputs[0].shape)
    if out_shape != tuple(out_dims):
        raise ArtifactRejected(
            f"detector: dummy forward shape {out_shape} disagrees with declared {tuple(out_dims)}"
        )

    return DetectorContract(
        path=path,
        sha256=sha256_of(path),
        input_name=input_name,
        imgsz=imgsz,
        output_kind=output_kind,
        person_class=person_class,
        session=session,
    )


def validate_embedder(path: Path) -> EmbedderContract:
    """Validates an ONNX file against the embedder role criteria."""
    try:
        _check_artifact_size(path)
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
    except Exception as err:
        raise ArtifactRejected(f"embedder: invalid ONNX file '{path.name}': {err}") from err

    if len(model.graph.input) != 1:
        raise ArtifactRejected(f"embedder: expected exactly one graph input, got {len(model.graph.input)}")

    inp = model.graph.input[0]
    input_name = inp.name
    if inp.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ArtifactRejected("embedder: input tensor must use float32")
    shape = inp.type.tensor_type.shape.dim
    dims_raw = [(d.dim_value, d.dim_param) for d in shape]
    if len(dims_raw) != 4:
        raise ArtifactRejected(f"embedder: input must be rank-4 [batch, 3, H, W]; got rank {len(dims_raw)}")

    channels = dims_raw[1]
    height, width = dims_raw[2], dims_raw[3]
    if channels != (3, "") and channels != (3, "3"):
        raise ArtifactRejected(f"embedder: input must have 3 channels; got {channels}")
    if not (isinstance(height[0], int) and height[0] > 0 and isinstance(width[0], int) and width[0] > 0):
        raise ArtifactRejected(
            f"embedder: input H and W must be static integers; got H={height}, W={width}"
        )
    h, w = int(height[0]), int(width[0])

    out_info = model.graph.output
    if len(out_info) != 1:
        raise ArtifactRejected(f"embedder: expected exactly one graph output, got {len(out_info)}")
    if out_info[0].type.tensor_type.elem_type not in (
        onnx.TensorProto.FLOAT,
        onnx.TensorProto.FLOAT16,
    ):
        raise ArtifactRejected("embedder: output tensor must use float32 or float16")
    out_rank = len(out_info[0].type.tensor_type.shape.dim)
    if out_rank != 2:
        raise ArtifactRejected(f"embedder: output must be rank-2 [batch, dim]; got rank {out_rank}")

    session = _create_session(path)
    batch = dims_raw[0][0] if isinstance(dims_raw[0][0], int) and dims_raw[0][0] > 0 else 1
    dummy = np.zeros((batch, 3, h, w), dtype=np.float32)
    outputs = _run_dummy(session, {input_name: dummy})
    embedding = outputs[0]
    if embedding.ndim != 2:
        raise ArtifactRejected(f"embedder: dummy forward output rank {embedding.ndim}, expected 2")
    embedding_dim = int(embedding.shape[1])
    if embedding_dim < _MIN_EMBEDDING_DIM:
        raise ArtifactRejected(
            f"embedder: embedding dim {embedding_dim} < {_MIN_EMBEDDING_DIM}"
        )

    return EmbedderContract(
        path=path,
        sha256=sha256_of(path),
        input_name=input_name,
        height=h,
        width=w,
        embedding_dim=embedding_dim,
        session=session,
    )
