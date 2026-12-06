import json
from pathlib import Path

from PIL import Image

from xvision.forge.data import load_dataset
from xvision.forge.data.types import FrameProvider, TrackingDataset
from xvision.forge.data.media import (
    DirectoryFrameGetter,
    VideoFrameGetter,
    ArchiveFrameGetter,
)
from xvision.forge.yolo.dataset_bridge import prepare_yolo_dataset


def _make_frame_dir(tmp_path: Path, count: int, size: tuple[int, int] = (32, 24)) -> Path:
    d = tmp_path / "frames"
    d.mkdir()
    for i in range(count):
        Image.new("RGB", size, color=(i * 5 % 255, 100, 100)).save(d / f"frame_{i:05d}.png")
    return d


def _annotations(count: int) -> dict[int, object]:
    anns = {}
    for i in range(count):
        anns[i] = {
            "frame_index": i,
            "objects": (
                {
                    "box": {"x1": 2.0, "y1": 2.0, "x2": 12.0, "y2": 14.0},
                    "category_id": 1,
                    "track_id": 1,
                },
            ),
        }
    return anns


def test_directory_video_archive_providers(tmp_path: Path):
    frame_dir = _make_frame_dir(tmp_path, 5)
    ds = load_dataset(frame_dir, _write_coco(tmp_path, 5))
    assert len(ds) == 5
    img = ds.frame_provider.get_frame(2)
    assert img.size == (32, 24)
    assert ds.annotations[1].objects[0].box.x2 == 12.0


def _write_coco(tmp_path: Path, count: int) -> Path:
    data = {
        "categories": [{"id": 1, "name": "person"}],
        "images": [{"id": i, "width": 32, "height": 24} for i in range(count)],
        "annotations": [
            {"image_id": i, "category_id": 1, "bbox": [2.0, 2.0, 10.0, 12.0]}
            for i in range(count)
        ],
    }
    p = tmp_path / "coco.json"
    p.write_text(json.dumps(data))
    return p


def test_coco_parse(tmp_path: Path):
    from xvision.forge.data import parse_annotations, classify_annotation_file

    p = _write_coco(tmp_path, 3)
    anns = parse_annotations(classify_annotation_file(p))
    assert set(anns.keys()) == {0, 1, 2}
    assert anns[0].objects[0].box.x1 == 2.0
    assert anns[0].objects[0].box.y2 == 14.0


def test_mot_parse(tmp_path: Path):
    from xvision.forge.data import parse_annotations, classify_annotation_file

    p = tmp_path / "mot.txt"
    p.write_text(
        "1, 1, 2, 2, 10, 12, -1, 1, 1\n"
        "2, 1, 4, 4, 10, 12, -1, 1, 1\n"
        "3, 1, -1, 4, 0, 0, -1, 1, 1\n"  # degenerate, skipped
    )
    anns = parse_annotations(classify_annotation_file(p))
    assert set(anns.keys()) == {0, 1, 2}
    assert len(anns[0].objects) == 1
    assert len(anns[2].objects) == 0


def test_bridge_split_and_labels(tmp_path: Path):
    total = 10
    frame_dir = _make_frame_dir(tmp_path, total)
    ds = load_dataset(frame_dir, _write_coco(tmp_path, total))

    result = prepare_yolo_dataset(ds, tmp_path / "yolo_ds")
    assert result["train_frames"] == 9
    assert result["val_frames"] == 1

    imgs_train = tmp_path / "yolo_ds" / "images" / "train"
    imgs_val = tmp_path / "yolo_ds" / "images" / "val"
    assert sorted(p.name for p in imgs_train.iterdir()) == [f"frame_{i:06d}.jpg" for i in range(9)]
    assert sorted(p.name for p in imgs_val.iterdir()) == ["frame_000009.jpg"]

    label = (tmp_path / "yolo_ds" / "labels" / "train" / "frame_000000.txt").read_text()
    # box (2,2)-(12,14) in 32x24 -> cx=7/32=0.21875, cy=8/24=0.3333, w=10/32=0.3125, h=12/24=0.5
    assert label == "0 0.218750 0.333333 0.312500 0.500000"

    yaml_text = (tmp_path / "yolo_ds" / "data.yaml").read_text()
    assert "train:" in yaml_text and "val:" in yaml_text
    assert "nc: 1" in yaml_text and "0: person" in yaml_text


def test_bridge_small_dataset_val_points_at_train(tmp_path: Path):
    total = 5
    frame_dir = _make_frame_dir(tmp_path, total)
    ds = load_dataset(frame_dir, _write_coco(tmp_path, total))

    prepare_yolo_dataset(ds, tmp_path / "yolo_ds")
    assert not (tmp_path / "yolo_ds" / "images" / "val").exists()
    yaml_text = (tmp_path / "yolo_ds" / "data.yaml").read_text()
    train_line = next(l for l in yaml_text.splitlines() if l.startswith("train:"))
    val_line = next(l for l in yaml_text.splitlines() if l.startswith("val:"))
    assert train_line.split(": ", 1)[1] == val_line.split(": ", 1)[1]


def test_bridge_empty_frames_materialized(tmp_path: Path):
    # 10 frames, no annotations at all -> every label file exists, empty
    frame_dir = _make_frame_dir(tmp_path, 10)
    empty_coco = tmp_path / "coco.json"
    empty_coco.write_text(json.dumps({"categories": [], "images": [], "annotations": []}))
    ds = load_dataset(frame_dir, empty_coco)
    prepare_yolo_dataset(ds, tmp_path / "yolo_ds")
    for i in range(9):
        p = tmp_path / "yolo_ds" / "labels" / "train" / f"frame_{i:06d}.txt"
        assert p.exists() and p.read_text() == ""


def test_frame_getters_pickleable():
    import pickle

    assert pickle.dumps(DirectoryFrameGetter(paths=()))
    assert pickle.dumps(VideoFrameGetter(file_path=Path("x.mp4"), total_frames=1))
    assert pickle.dumps(ArchiveFrameGetter(archive_path=Path("x.zip"), names=()))
