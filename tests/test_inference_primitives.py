import numpy as np
import pytest

from xvision.inference.detector import Detector, LetterboxTransform
from xvision.inference.reid import Embedder
from xvision.inference.stream.frames import resize_to_fit


def test_letterbox_transform_tracks_source_dimensions_and_padding():
    transform = LetterboxTransform.compute(1920, 1080, 640)
    assert transform.frame_w == 1920
    assert transform.frame_h == 1080
    assert transform.to_native(320, 320) == pytest.approx((960, 540))


def test_resize_to_fit_preserves_aspect_ratio():
    frame = np.full((100, 200, 3), 255, dtype=np.uint8)
    resized = resize_to_fit(frame, 100, 100)
    assert resized.shape == (100, 100, 3)
    assert np.all(resized[0] == 0)
    assert np.all(resized[25:75, :, :] == 255)


def test_embed_keeps_invalid_crop_rows_aligned(monkeypatch):
    embedder = object.__new__(Embedder)
    embedder._contract = type("Contract", (), {"embedding_dim": 2})()
    embedder._batch_size = 8
    monkeypatch.setattr(
        embedder,
        "_embed_batch",
        lambda crops: np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(crops), 1)),
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = embedder.embed(frame, [(0, 0, 20, 20), (150, 150, 170, 170), (30, 30, 50, 50)])
    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result[0], [1, 0])
    np.testing.assert_array_equal(result[1], [0, 0])
    np.testing.assert_array_equal(result[2], [1, 0])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"score_threshold": -0.1}, "score_threshold"),
        ({"score_threshold": 1.1}, "score_threshold"),
        ({"nms_iou": -0.1}, "nms_iou"),
        ({"nms_iou": 1.1}, "nms_iou"),
    ],
)
def test_detector_rejects_invalid_thresholds(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Detector(None, **kwargs)
