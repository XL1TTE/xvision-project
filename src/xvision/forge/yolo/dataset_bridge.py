from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable

from PIL import Image

from ..data.types import TrackingDataset


def prepare_yolo_dataset(
    dataset: TrackingDataset,
    output_dir: Path,
    val_fraction: float = 0.1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Path | int]:
    """Converts a TrackingDataset into an ultralytics YOLO detection dataset.

    Layout:
        output_dir/images/train/frame_000000.jpg ...
        output_dir/images/val/...            (last 10% of frames, when total >= 10)
        output_dir/labels/train/frame_000000.txt ...  lines: `0 cx cy w h` (normalized)
        output_dir/data.yaml                 (train/val paths, names {0: person}, nc: 1)

    Invariants:
    - class is always 0 (person); source category_id is ignored.
    - corner boxes are converted to normalized center boxes and clamped; degenerate
      boxes are skipped.
    - every frame index is materialized (empty label file when no annotations) so
      frame indices stay dense and aligned between images and labels.
    - with total < 10, all frames go to train and val points at train (ultralytics
      requires a val split).
    """
    provider = dataset.frame_provider
    total = provider.total_frames
    output_dir = Path(output_dir)

    images_train = output_dir / "images" / "train"
    labels_train = output_dir / "labels" / "train"
    images_val = output_dir / "images" / "val"
    labels_val = output_dir / "labels" / "val"

    has_val_split = total >= 10
    if has_val_split:
        n_train = math.floor(total * (1 - val_fraction))
        images_val.mkdir(parents=True, exist_ok=True)
        labels_val.mkdir(parents=True, exist_ok=True)
    else:
        n_train = total
    images_train.mkdir(parents=True, exist_ok=True)
    labels_train.mkdir(parents=True, exist_ok=True)

    def convert_frame(idx: int) -> None:
        split_val = has_val_split and idx >= n_train
        images_dir = images_val if split_val else images_train
        labels_dir = labels_val if split_val else labels_train

        image: Image.Image = provider.get_frame(idx)
        width, height = image.size
        image.save(images_dir / f"frame_{idx:06d}.jpg", format="JPEG")

        lines: list[str] = []
        frame_ann = dataset.annotations.get(idx)
        if frame_ann is not None:
            for obj in frame_ann.objects:
                x1 = min(max(obj.box.x1, 0.0), width)
                y1 = min(max(obj.box.y1, 0.0), height)
                x2 = min(max(obj.box.x2, 0.0), width)
                y2 = min(max(obj.box.y2, 0.0), height)
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 0 or bh <= 0:
                    continue
                cx = (x1 + x2) / 2 / width
                cy = (y1 + y2) / 2 / height
                nw = bw / width
                nh = bh / height
                lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        (labels_dir / f"frame_{idx:06d}.txt").write_text("\n".join(lines), encoding="utf-8")

    # Frame conversion is independent per index and dominated by I/O + JPEG encode
    # (cv2 reads and PIL encodes release the GIL), so a small thread pool gives a
    # real speedup. Frame getters open their resource per call, which keeps them
    # thread-safe. Small datasets skip the pool overhead entirely.
    if total >= 16:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        max_workers = min(4, (os.cpu_count() or 1))
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="XVISION-Bridge") as pool:
            futures = {pool.submit(convert_frame, idx): idx for idx in range(total)}
            for future in as_completed(futures):
                future.result()  # propagate the first conversion failure
                done += 1
                if progress is not None and (done % 25 == 0 or done == total):
                    progress(done, total)
    else:
        for idx in range(total):
            convert_frame(idx)
            if progress is not None:
                progress(idx + 1, total)

    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"train: {images_train.resolve()}",
                f"val: {images_val.resolve() if has_val_split else images_train.resolve()}",
                "names:",
                "  0: person",
                "nc: 1",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "root": output_dir,
        "data_yaml": data_yaml,
        "total_frames": total,
        "train_frames": n_train,
        "val_frames": total - n_train if has_val_split else 0,
    }
