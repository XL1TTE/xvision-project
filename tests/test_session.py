import time
from pathlib import Path

from xvision.forge.session import SessionManager, SessionRecord


def test_create_and_list_sessions(tmp_path: Path):
    mgr = SessionManager(tmp_path)
    rec = mgr.create(name="demo", architecture="yolo_v8_n")

    assert rec.metadata.name == "demo"
    assert rec.metadata.architecture == "yolo_v8_n"
    assert rec.run_dir == rec.checkpoints_dir / "yolo"
    assert rec.checkpoints_dir.is_dir() and rec.exports_dir.is_dir()

    listed = mgr.list()
    assert len(listed) == 1
    assert listed[0].metadata.session_id == rec.metadata.session_id

    fetched = mgr.get(rec.metadata.session_id)
    assert fetched.metadata == rec.metadata


def test_corrupt_session_skipped(tmp_path: Path):
    mgr = SessionManager(tmp_path)
    good = mgr.create(name="good", architecture="yolo_v8_n")

    bad_dir = mgr.sessions_dir / "bad-id"
    bad_dir.mkdir()
    (bad_dir / "metadata.json").write_text("{not json")
    empty_dir = mgr.sessions_dir / "empty"
    empty_dir.mkdir()

    listed = mgr.list()
    assert [r.metadata.session_id for r in listed] == [good.metadata.session_id]


def test_get_missing_raises(tmp_path: Path):
    mgr = SessionManager(tmp_path)
    try:
        mgr.get("does-not-exist")
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass


def test_derived_epoch_and_losses_from_artifacts(tmp_path: Path):
    """Session state derives from ultralytics artifacts, not metadata.json."""
    import torch

    mgr = SessionManager(tmp_path)
    rec = mgr.create(name="s", architecture="yolo_v8_n")
    weights = rec.run_dir / "weights"
    weights.mkdir(parents=True)

    # no cumulative epoch simulation -> no artifacts yet -> zeros/None
    assert rec.checkpoint_epoch() == 0
    assert rec.read_losses() == (None, None)

    # simulate ultralytics last.pt mid-run with epoch=4 (0-based, not stripped yet)
    torch.save({"epoch": 4, "best_fitness": 0.5}, weights / "last.pt")
    assert rec.checkpoint_epoch() == 4

    # results.csv with three loss columns
    csv = rec.run_dir / "results.csv"
    rows = [
        "epoch,train/box_loss,train/cls_loss,train/dfl_loss",
        "1,0.5,0.3,0.2",
        "2,0.4,0.2,0.2",
        "3,0.45,0.25,0.3",
    ]
    csv.write_text("\n".join(rows))
    last_loss, best_loss = rec.read_losses()
    assert last_loss == round((0.45 + 0.25 + 0.3) / 3, 4)
    assert best_loss == round((0.4 + 0.2 + 0.2) / 3, 4)

    # latest checkpoint by st_mtime
    time.sleep(0.01)
    torch.save({"epoch": 5}, weights / "epochN.pt")
    assert rec.latest_checkpoint().name == "epochN.pt"
    (weights / "epochN.pt").unlink()
    assert rec.latest_checkpoint().name == "last.pt"
