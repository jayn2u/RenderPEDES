"""Append-only intermediate storage, so a multi-day run survives being killed.

One JSONL line per captioned crop, flushed immediately. Restarting reads back the
`file_path`s already done and skips them, which is also what lets a small pilot run
grow into the full run without discarding its work.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .captioner import Caption
from .dataset import Crop


@dataclass(slots=True)
class CaptionedCrop:
    file_path: str
    identity: int
    scene: int
    camera: int
    frame: int
    split: str
    captions: list[str]
    personas: list[str]
    raw: list[str]
    model: str
    prompt_version: str
    upscale: int
    think: bool
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def build(
        cls,
        crop: Crop,
        captions: list[Caption],
        *,
        model: str,
        prompt_version: str,
        upscale: int,
        think: bool,
    ) -> CaptionedCrop:
        return cls(
            file_path=crop.file_path,
            identity=crop.identity,
            scene=crop.scene,
            camera=crop.camera,
            frame=crop.frame,
            split=crop.split,
            captions=[c.text for c in captions],
            personas=[c.persona for c in captions],
            raw=[c.raw for c in captions],
            model=model,
            prompt_version=prompt_version,
            upscale=upscale,
            think=think,
        )


class CaptionStore:
    """Append-only JSONL with a companion failure log."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.failures_path = path.with_name(path.stem + ".failures.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def done(self) -> set[str]:
        """`file_path`s already captioned. Malformed trailing lines are ignored."""
        if not self.path.exists():
            return set()
        done = set()
        with self.path.open() as handle:
            for line in handle:
                try:
                    done.add(json.loads(line)["file_path"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a line torn by a kill mid-write; it will be redone
        return done

    def append(self, record: CaptionedCrop) -> None:
        self._write(self.path, asdict(record))

    def fail(self, crop: Crop, error: str) -> None:
        self._write(
            self.failures_path,
            {
                "file_path": crop.file_path,
                "identity": crop.identity,
                "error": error,
                "at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def _write(self, path: Path, payload: dict) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock, path.open("a") as handle:
            handle.write(line)
            handle.flush()

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        records = []
        with self.path.open() as handle:
            for line in handle:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records
