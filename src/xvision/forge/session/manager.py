from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Session layout (identity on disk, training state derived on read):
#   .xvisor/sessions/<uuid4>/metadata.json     {session_id, name, architecture, created_at}
#   .xvisor/sessions/<uuid4>/checkpoints/      ultralytics project dir -> yolo/weights/*.pt
#   .xvisor/sessions/<uuid4>/exports/          manifest-free ONNX exports + hashes

ULTRALYTICS_RUN_NAME = "yolo"


@dataclass(frozen=True)
class SessionMetadata:
    session_id: str
    name: str
    architecture: str
    created_at: float


@dataclass(frozen=True)
class SessionRecord:
    metadata: SessionMetadata
    session_dir: Path
    checkpoints_dir: Path
    exports_dir: Path
    run_dir: Path  # ultralytics save_dir: checkpoints/yolo

    # --- derived training state (read from artifacts, never stored) -------------
    # NOTE: ultralytics deletes results.csv and strips `epoch` on
    # every non-resume run, so nothing cumulative is derived here. Numbers are
    # per-run; training progress itself lives in the weights.

    def latest_checkpoint(self) -> Optional[Path]:
        """Latest .pt in the weights dir by st_mtime (ultralytics writes last/best/epochN)."""
        weights = self.run_dir / "weights"
        if not weights.is_dir():
            return None
        candidates = [p for p in weights.glob("*.pt") if p.is_file()]
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.stat().st_mtime)

    def checkpoint_epoch(self) -> int:
        """Epoch index stored in last.pt, 0 when stripped/absent.

        Non-negative only for interrupted or crashed runs (strip_optimizer resets
        it to -1 after a completed run). Display-only input for
        TrainStartEvent.resumed_from_epoch.
        """
        ckpt_path = self.run_dir / "weights" / "last.pt"
        if not ckpt_path.is_file():
            return 0
        import torch

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        epoch = ckpt.get("epoch", -1) if isinstance(ckpt, dict) else -1
        return int(epoch) if epoch >= 0 else 0

    def read_losses(self) -> tuple[Optional[float], Optional[float]]:
        """(last_loss, best_loss) averaged over the three loss columns of results.csv."""
        csv_path = self.run_dir / "results.csv"
        if not csv_path.is_file():
            return (None, None)
        import csv

        loss_columns = [
            "train/box_loss",
            "train/cls_loss",
            "train/dfl_loss",
        ]
        averages: list[float] = []
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return (None, None)
        for row in rows:
            values = [row.get(c) for c in loss_columns]
            if any(v in (None, "") for v in values):
                continue
            averages.append(sum(float(v) for v in values) / len(values))
        if not averages:
            return (None, None)
        return (round(averages[-1], 4), round(min(averages), 4))


class SessionManager:
    """Creates and enumerates sessions. Identity only; training state is derived."""

    def __init__(self, base_dir: Path) -> None:
        self._base = Path(base_dir)

    @property
    def sessions_dir(self) -> Path:
        return self._base / ".xvisor" / "sessions"

    def create(self, name: str, architecture: str) -> SessionRecord:
        session_id = str(uuid.uuid4())
        session_dir = self.sessions_dir / session_id
        checkpoints_dir = session_dir / "checkpoints"
        exports_dir = session_dir / "exports"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        exports_dir.mkdir(parents=True, exist_ok=True)

        metadata = SessionMetadata(
            session_id=session_id,
            name=name,
            architecture=architecture,
            created_at=time.time(),
        )
        (session_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "session_id": metadata.session_id,
                    "name": metadata.name,
                    "architecture": metadata.architecture,
                    "created_at": metadata.created_at,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return SessionRecord(
            metadata=metadata,
            session_dir=session_dir,
            checkpoints_dir=checkpoints_dir,
            exports_dir=exports_dir,
            run_dir=checkpoints_dir / ULTRALYTICS_RUN_NAME,
        )

    def list(self) -> list[SessionRecord]:
        """All valid sessions, corrupt dirs skipped silently (old contract)."""
        records: list[SessionRecord] = []
        if not self.sessions_dir.is_dir():
            return records
        for session_dir in self.sessions_dir.iterdir():
            if not session_dir.is_dir():
                continue
            record = self._load_one(session_dir)
            if record is not None:
                records.append(record)
        return records

    def get(self, session_id: str) -> SessionRecord:
        session_dir = self.sessions_dir / session_id
        record = self._load_one(session_dir)
        if record is None:
            raise FileNotFoundError(f"Session not found or corrupt: '{session_id}'")
        return record

    def _load_one(self, session_dir: Path) -> Optional[SessionRecord]:
        meta_path = session_dir / "metadata.json"
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        try:
            metadata = SessionMetadata(
                session_id=data["session_id"],
                name=data["name"],
                architecture=data["architecture"],
                created_at=float(data["created_at"]),
            )
        except Exception:
            return None
        checkpoints_dir = session_dir / "checkpoints"
        exports_dir = session_dir / "exports"
        return SessionRecord(
            metadata=metadata,
            session_dir=session_dir,
            checkpoints_dir=checkpoints_dir,
            exports_dir=exports_dir,
            run_dir=checkpoints_dir / ULTRALYTICS_RUN_NAME,
        )
