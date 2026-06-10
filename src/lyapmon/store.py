"""Persistence for monitor history and detector state across pipeline cycles.

Airflow tasks are short-lived processes, so the monitor must rebuild itself
from storage every cycle. The default store is a single JSONL file on a
shared volume: one record per cycle plus a rolling ``_checkpoint`` record
holding the fitted baseline and detector state. JSONL keeps the history
greppable and trivially diffable during demos and incident reviews.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

__all__ = ["JSONLStore", "InMemoryStore"]

CHECKPOINT_KEY = "_checkpoint"


class InMemoryStore:
    def __init__(self):
        self.records: list[dict[str, Any]] = []
        self.checkpoint: dict[str, Any] | None = None

    def append(self, record: dict[str, Any]) -> None:
        self.records.append(record)

    def save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self.checkpoint = checkpoint

    def load(self) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        return list(self.records), self.checkpoint


class JSONLStore:
    """Append-only JSONL history with an atomically updated checkpoint file.

    ``path`` holds one JSON object per line (cycle records); the checkpoint
    lives next to it as ``<path>.ckpt.json`` and is rewritten atomically so a
    crash mid-cycle never corrupts the monitor's ability to restart.
    """

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.ckpt_path = self.path.with_suffix(self.path.suffix + ".ckpt.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(checkpoint, fh, sort_keys=True)
            os.replace(tmp, self.ckpt_path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def load(self) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        records: list[dict[str, Any]] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        checkpoint = None
        if self.ckpt_path.exists():
            checkpoint = json.loads(self.ckpt_path.read_text(encoding="utf-8"))
        return records, checkpoint
