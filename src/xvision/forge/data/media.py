from __future__ import annotations

import tarfile
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image

from .types import (
    FrameProvider,
    MediaType,
    ImageDirectoryMedia,
    VideoFileMedia,
    ArchiveMedia,
    LocalFile,
    LocalDirectory,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
# Only formats we can actually extract (plan: zip via zipfile, tar via tarfile;
# .7z intentionally unsupported — clear rejection instead of a crash).
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".tar.bz2"}
TAR_SUFFIXES = (".tar.gz", ".tar.bz2", ".tar")


# --- Source detection (chain of responsibility: dir -> file) -------------------


def detect_source(raw_path: str | Path) -> LocalFile | LocalDirectory:
    path = Path(raw_path)
    if path.is_dir():
        return LocalDirectory(path=path.resolve())
    if path.is_file():
        return LocalFile(path=path.resolve())
    raise ValueError(f"Unable to determine input source for: '{raw_path}'")


# --- Media classification -------------------------------------------------------


def classify_media(source: LocalFile | LocalDirectory) -> MediaType:
    match source:
        case LocalDirectory(path):
            images = tuple(
                sorted(
                    p.resolve()
                    for p in path.iterdir()
                    if p.suffix.lower() in IMAGE_EXTENSIONS
                )
            )
            if not images:
                raise ValueError(f"Directory contains no supported image frames: '{path}'")
            return ImageDirectoryMedia(directory_path=path, image_paths=images)

        case LocalFile(path):
            ext = path.suffix.lower()
            name = path.name.lower()
            is_archive = ext in ARCHIVE_EXTENSIONS or any(name.endswith(sfx) for sfx in TAR_SUFFIXES)
            if ext in VIDEO_EXTENSIONS:
                return VideoFileMedia(file_path=path)
            elif is_archive:
                return ArchiveMedia(archive_path=path)
            else:
                raise ValueError(
                    f"Unsupported media file format: '{ext or name}' for file '{path}' "
                    f"(supported: video {sorted(VIDEO_EXTENSIONS)}, archive {sorted(ARCHIVE_EXTENSIONS)} + .tar.gz)"
                )


# --- Pickleable frame getters (worker-process safe) ------------------------------


@dataclass(frozen=True)
class DirectoryFrameGetter:
    """Pickleable frame getter for loose image directories."""
    paths: tuple[Path, ...]

    def __call__(self, idx: int) -> Image.Image:
        if idx < 0 or idx >= len(self.paths):
            raise IndexError(f"Frame index {idx} out of range [0, {len(self.paths)})")
        return Image.open(self.paths[idx]).convert("RGB")


@dataclass
class VideoFrameGetter:
    """Pickleable frame getter for video files (opens per call: process-safe)."""
    file_path: Path
    total_frames: int

    def __call__(self, idx: int) -> Image.Image:
        import cv2  # type: ignore

        if idx < 0 or idx >= self.total_frames:
            raise IndexError(f"Frame index {idx} out of range [0, {self.total_frames})")

        cap = cv2.VideoCapture(str(self.file_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: '{self.file_path}'")

        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = cap.read()
            if not success or frame is None:
                raise IndexError(f"Failed to read frame {idx} from video: '{self.file_path}'")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)
        finally:
            cap.release()


@dataclass(frozen=True)
class ArchiveFrameGetter:
    """Pickleable frame getter for zip archives."""
    archive_path: Path
    names: tuple[str, ...]

    def __call__(self, idx: int) -> Image.Image:
        if idx < 0 or idx >= len(self.names):
            raise IndexError(f"Frame index {idx} out of range [0, {len(self.names)})")

        with zipfile.ZipFile(self.archive_path, "r") as archive:
            with archive.open(self.names[idx]) as stream:
                return Image.open(BytesIO(stream.read())).convert("RGB")


# --- FrameProvider resolution ----------------------------------------------------


def extract_from_directory(media: ImageDirectoryMedia) -> FrameProvider:
    getter = DirectoryFrameGetter(paths=media.image_paths)
    return FrameProvider(total_frames=len(media.image_paths), get_frame=getter)


def extract_from_video(media: VideoFileMedia) -> FrameProvider:
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(media.file_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: '{media.file_path}'")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    getter = VideoFrameGetter(file_path=media.file_path, total_frames=total)
    return FrameProvider(total_frames=total, get_frame=getter)


def extract_from_archive(media: ArchiveMedia) -> FrameProvider:
    """FrameProvider over an archive of images (zip via zipfile, tar via tarfile)."""
    path = media.archive_path
    name = path.name.lower()

    if name.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as archive:
            names = tuple(
                sorted(
                    n
                    for n in archive.namelist()
                    if Path(n).suffix.lower() in IMAGE_EXTENSIONS and not n.startswith("__MACOSX/")
                )
            )
            getter = ArchiveFrameGetter(archive_path=path, names=names)
    elif name.endswith(TAR_SUFFIXES):
        with tarfile.open(path, "r:*") as archive:
            names = tuple(
                sorted(
                    m.name
                    for m in archive.getmembers()
                    if m.isfile() and Path(m.name).suffix.lower() in IMAGE_EXTENSIONS
                )
            )
            getter = _TarFrameGetter(archive_path=path, names=names)
    else:
        raise ValueError(
            f"Unsupported archive format: '{path.name}' (supported: .zip, .tar, .tar.gz, .tar.bz2)"
        )

    if not names:
        raise ValueError(f"Archive contains no supported image frames: '{path}'")

    return FrameProvider(total_frames=len(names), get_frame=getter)


@dataclass(frozen=True)
class ArchiveFrameGetter:
    """Pickleable frame getter for zip archives."""
    archive_path: Path
    names: tuple[str, ...]

    def __call__(self, idx: int) -> Image.Image:
        if idx < 0 or idx >= len(self.names):
            raise IndexError(f"Frame index {idx} out of range [0, {len(self.names)})")

        with zipfile.ZipFile(self.archive_path, "r") as archive:
            with archive.open(self.names[idx]) as stream:
                return Image.open(BytesIO(stream.read())).convert("RGB")


@dataclass(frozen=True)
class _TarFrameGetter:
    """Pickleable frame getter for tar/tar.gz archives."""
    archive_path: Path
    names: tuple[str, ...]

    def __call__(self, idx: int) -> Image.Image:
        if idx < 0 or idx >= len(self.names):
            raise IndexError(f"Frame index {idx} out of range [0, {len(self.names)})")
        with tarfile.open(self.archive_path, "r:*") as archive:
            member = archive.getmember(self.names[idx])
            stream = archive.extractfile(member)
            if stream is None:
                raise IndexError(f"Failed to read archive member '{self.names[idx]}'")
            return Image.open(BytesIO(stream.read())).convert("RGB")


def resolve_frame_provider(media: MediaType) -> FrameProvider:
    match media:
        case ImageDirectoryMedia() as m:
            return extract_from_directory(m)
        case VideoFileMedia() as m:
            return extract_from_video(m)
        case ArchiveMedia() as m:
            return extract_from_archive(m)
