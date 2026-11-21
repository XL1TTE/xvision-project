from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from .types import (
    AnnotationFormat,
    CocoJsonAnnotation,
    MotTxtAnnotation,
    FrameAnnotation,
    ObjectAnnotation,
    BoundingBox,
)


def classify_annotation_file(file_path: Path) -> AnnotationFormat:
    if not file_path.exists():
        raise FileNotFoundError(f"Annotation file does not exist: '{file_path}'")

    match file_path.suffix.lower():
        case ".json":
            return CocoJsonAnnotation(file_path=file_path)
        case ".txt" | ".csv":
            return MotTxtAnnotation(file_path=file_path)
        case _:
            raise ValueError(
                f"Unsupported annotation file format: '{file_path.suffix}' for file '{file_path}'"
            )


def parse_coco_json(
    annotation: CocoJsonAnnotation,
    target_category_name: str = "person",
) -> dict[int, FrameAnnotation]:
    with open(annotation.file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Identify category_id for human/person
    categories = data.get("categories", [])
    person_cat_ids = {
        cat["id"]
        for cat in categories
        if cat.get("name", "").lower() == target_category_name.lower()
    }

    # If no categories defined, fallback to ID 1 as standard COCO person
    if not person_cat_ids:
        person_cat_ids = {1}

    # 2. Map image_id to 0-based frame index based on sorted images list
    images = sorted(data.get("images", []), key=lambda img: img.get("id", 0))
    image_id_to_frame_idx: dict[int, int] = {
        img["id"]: idx for idx, img in enumerate(images)
    }

    # 3. Collect objects grouped by image_id
    grouped_objects: Dict[int, List[ObjectAnnotation]] = defaultdict(list)
    for ann in data.get("annotations", []):
        cat_id = ann.get("category_id")
        if cat_id not in person_cat_ids:
            continue

        image_id = ann.get("image_id")
        if image_id not in image_id_to_frame_idx:
            continue

        # COCO bbox format: [x, y, width, height]
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            continue

        x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if w <= 0 or h <= 0:
            continue

        x1 = x
        y1 = y
        x2 = x + w
        y2 = y + h

        grouped_objects[image_id].append(
            ObjectAnnotation(
                box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                category_id=1,
                track_id=ann.get("track_id", None),
            )
        )

    # 4. Construct FrameAnnotation for every image in the dataset
    result: dict[int, FrameAnnotation] = {}
    for img in images:
        img_id = img["id"]
        frame_idx = image_id_to_frame_idx[img_id]
        objects = tuple(grouped_objects.get(img_id, []))
        result[frame_idx] = FrameAnnotation(frame_index=frame_idx, objects=objects)

    return result


def parse_mot_txt(annotation: MotTxtAnnotation) -> dict[int, FrameAnnotation]:
    """Parses MOTChallenge ground truth file.

    Format per line:
    <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>
    """
    grouped_objects: Dict[int, List[ObjectAnnotation]] = defaultdict(list)
    all_frames: set[int] = set()

    with open(annotation.file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for line in reader:
            if not line or len(line) < 6:
                continue

            # Strip whitespace
            parts = [p.strip() for p in line]

            # 1-based frame number in MOT format
            frame_num = int(float(parts[0]))
            # Convert to 0-based frame index
            frame_idx = max(0, frame_num - 1)
            all_frames.add(frame_idx)

            track_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])

            if w <= 0 or h <= 0:
                continue

            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h

            grouped_objects[frame_idx].append(
                ObjectAnnotation(
                    box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    category_id=1,
                    track_id=track_id,
                )
            )

    result: dict[int, FrameAnnotation] = {}
    if not all_frames:
        return result

    max_frame = max(all_frames)
    for idx in range(max_frame + 1):
        objects = tuple(grouped_objects.get(idx, []))
        result[idx] = FrameAnnotation(frame_index=idx, objects=objects)

    return result


def parse_annotations(format_meta: AnnotationFormat) -> dict[int, FrameAnnotation]:
    match format_meta:
        case CocoJsonAnnotation() as coco:
            return parse_coco_json(coco)
        case MotTxtAnnotation() as mot:
            return parse_mot_txt(mot)
