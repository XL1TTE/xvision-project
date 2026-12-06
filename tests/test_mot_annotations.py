import pytest

from xvision.forge.data.annotations import MotTxtAnnotation, parse_mot_txt


def _write_mot(path, rows):
    path.write_text("\n".join(",".join(str(c) for c in row) for row in rows), encoding="utf-8")
    return MotTxtAnnotation(file_path=path)


def test_mot_gt_filters_distractors_and_ignored_boxes(tmp_path):
    ann = _write_mot(
        tmp_path / "gt.txt",
        [
            # frame, id, x, y, w, h, conf, class, visibility
            [1, 1, 10, 10, 20, 40, -1, 1, 1.0],    # pedestrian: kept
            [1, 2, 30, 10, 20, 40, -1, 2, 0.5],    # person on vehicle: kept
            [1, 3, 50, 10, 20, 40, -1, 7, 0.1],    # static person: kept
            [1, 4, 70, 10, 20, 40, -1, 8, 1.0],    # distractor: dropped
            [1, 5, 90, 10, 20, 40, -1, 12, 1.0],   # reflection: dropped
            [1, 6, 110, 10, 20, 40, 0, 1, 1.0],    # ignore region: dropped
            [1, 7, 130, 10, 20, 40, -1, 1, 0.0],   # zero visibility: dropped
            [1, 8, 150, 10, 20, 40, 1, 1, 1.0],    # conf=1 convention (repackaged sets): kept
            [2, 1, 12, 12, 20, 40, -1, 1, 1.0],    # next frame
        ],
    )
    result = parse_mot_txt(ann)
    assert len(result[0].objects) == 4
    assert len(result[1].objects) == 1


def test_mot_det_file_rejected_with_clear_error(tmp_path):
    # det.txt: 7 columns, real-valued confidence, no class/visibility
    det = _write_mot(
        tmp_path / "det.txt",
        [
            [1, 101, 10.5, 10.0, 20.0, 40.0, 0.97],
            [2, 101, 12.5, 11.0, 20.0, 40.0, 0.91],
        ],
    )
    with pytest.raises(ValueError, match="det\\.txt"):
        parse_mot_txt(det)


def test_mot_gt_conf_minus_one_is_not_mistaken_for_det(tmp_path):
    # GT-style file: conf == -1, full 9 columns -> must parse, not raise
    ann = _write_mot(
        tmp_path / "gt.txt",
        [[1, 1, 10, 10, 20, 40, -1, 1, 1.0]],
    )
    result = parse_mot_txt(ann)
    assert len(result[0].objects) == 1
