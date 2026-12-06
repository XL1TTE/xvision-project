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


# MOTChallenge GT classes counted as person-like for detection (per eval protocol):
# 1 = pedestrian, 2 = person on vehicle, 7 = static person.
_MOT_PERSON_CLASSES = frozenset({1, 2, 7})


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
    """Parses a MOTChallenge ground truth file.

    Format per line:
    <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>

    GT semantics (MOTChallenge eval protocol):
    - class ∈ {1 pedestrian, 2 person on vehicle, 7 static person} — distractors,
      reflections and other classes are excluded;
    - conf == -1 marks boxes considered for evaluation; conf == 0 rows are
      ignored regions;
    - visibility > 0 — zero-visibility boxes lie outside the frame.

    Detections files (det.txt: 7 columns, real-valued conf, no class/visibility)
    are not ground truth and are rejected explicitly instead of being silently
    mislabeled as GT.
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

            # Detections file, not ground truth (det.txt: conf is a real score)
            if len(parts) <= 8:
                conf_probe = float(parts[6])
                if conf_probe != -1:
                    raise ValueError(
                        f"'{annotation.file_path.name}' looks like a MOT detections file "
                        f"(det.txt), not ground truth: column 7 holds confidence scores. "
                        f"Provide a ground truth file (gt.txt) with conf = -1/0, class and "
                        f"visibility columns."
                    )

            # 1-based frame number in MOT format
            frame_num = int(float(parts[0]))
            # Convert to 0-based frame index
            frame_idx = max(0, frame_num - 1)
            all_frames.add(frame_idx)

            # GT columns: conf (7), class (8), visibility (9)
            if len(parts) >= 9:
                conf = float(parts[6])
                obj_class = int(float(parts[7]))
                visibility = float(parts[8])
                # conf semantics: -1 = considered (official MOTChallenge), 0 = ignored;
                # some repackaged MOT17 sets emit 1 for considered rows.
                if conf not in (-1.0, 1.0):
                    continue
                if obj_class not in _MOT_PERSON_CLASSES:
                    continue
                if visibility <= 0:
                    continue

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
