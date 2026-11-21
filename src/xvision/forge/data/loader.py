from __future__ import annotations

from pathlib import Path

from .types import TrackingDataset
from .media import (
    classify_media,
    detect_source,
    resolve_frame_provider,
)
from .annotations import classify_annotation_file, parse_annotations


def load_dataset(data_path: Path, annotations_path: Path) -> TrackingDataset:
    """Loads a TrackingDataset from raw media and annotation files."""
    if not data_path.exists():
        raise FileNotFoundError(f"Data source path does not exist: '{data_path}'")
    if not annotations_path.exists():
        raise FileNotFoundError(f"Annotations file does not exist: '{annotations_path}'")

    source = detect_source(data_path)

    media = classify_media(source)
    frame_provider = resolve_frame_provider(media)

    ann_meta = classify_annotation_file(annotations_path)
    annotations = parse_annotations(ann_meta)

    return TrackingDataset(frame_provider=frame_provider, annotations=annotations)
