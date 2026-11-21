from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Union

from PIL import Image


# --- Input sources (local only in xvision) -----------------------------------


@dataclass(frozen=True)
class LocalFile:
    path: Path


@dataclass(frozen=True)
class LocalDirectory:
    path: Path


InputSource = Union[LocalFile, LocalDirectory]


# --- Media variants -----------------------------------------------------------


@dataclass(frozen=True)
class ImageDirectoryMedia:
    directory_path: Path
    image_paths: tuple[Path, ...]


@dataclass(frozen=True)
class VideoFileMedia:
    file_path: Path


@dataclass(frozen=True)
class ArchiveMedia:
    archive_path: Path


MediaType = Union[ImageDirectoryMedia, VideoFileMedia, ArchiveMedia]


@dataclass(frozen=True)
class FrameProvider:
    total_frames: int
    get_frame: Callable[[int], Image.Image]


# --- Annotations ---------------------------------------------------------------


@dataclass(frozen=True)
class BoundingBox:
    """Bounding box in absolute pixel coordinates [x1, y1, x2, y2]."""
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class ObjectAnnotation:
    box: BoundingBox
    category_id: int = 1
    track_id: int | None = None


@dataclass(frozen=True)
class FrameAnnotation:
    frame_index: int
    objects: tuple[ObjectAnnotation, ...]


# Format discriminators
@dataclass(frozen=True)
class CocoJsonAnnotation:
    file_path: Path


@dataclass(frozen=True)
class MotTxtAnnotation:
    file_path: Path


AnnotationFormat = Union[CocoJsonAnnotation, MotTxtAnnotation]


# --- Loaded dataset (plain container; no torch coupling) -----------------------


@dataclass(frozen=True)
class TrackingDataset:
    frame_provider: FrameProvider
    annotations: dict[int, FrameAnnotation]

    def __len__(self) -> int:
        return self.frame_provider.total_frames
