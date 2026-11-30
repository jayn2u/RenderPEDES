from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

CLIP = ("timm/vit_base_patch16_clip_224.openai", "977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d")
WEIGHTS_FILE = "open_clip_model.safetensors"
PINNED_REF = f"{CLIP[0]}@{CLIP[1]}"


class ClipWeights(NamedTuple):
    path: Path
    sha256: str
    ref: str


def _snapshot_for(path: Path) -> tuple[Path, Path]:
    if path.name == WEIGHTS_FILE:
        snapshot = path.parent
    elif path.is_dir():
        snapshot = path
        path = snapshot / WEIGHTS_FILE
    else:
        raise ValueError(f"CLIP weights must be {WEIGHTS_FILE} in the pinned snapshot")
    if snapshot.name != CLIP[1] or path.name != WEIGHTS_FILE:
        raise ValueError(f"CLIP weights must resolve to {PINNED_REF}")
    return snapshot, path


def _resolve_uncached(value: str | Path | None) -> ClipWeights | None:
    if value is None:
        return None
    if str(value) == "openai":
        raise ValueError(f"unversioned CLIP weights are refused; use {PINNED_REF}")
    if "@" in str(value):
        if str(value) != PINNED_REF:
            raise ValueError(f"CLIP weights must use {PINNED_REF}")
        from .models import hub_cache, snapshot_dir

        snapshot = snapshot_dir(hub_cache(), *CLIP)
        path = snapshot / WEIGHTS_FILE
    else:
        snapshot, path = _snapshot_for(Path(value))
    from .models import _digest, _pin, check_snapshot, load_pins

    cache = snapshot.parents[2]
    pins = load_pins()
    problems = check_snapshot(*CLIP, cache=cache, pins=pins)
    if problems:
        from .fingerprint import StaleError

        raise StaleError(f"{PINNED_REF} is incomplete ({len(problems)} problems, first: {problems[0]})")
    pin = _pin(pins, *CLIP)
    for item in pin["files"]:
        if _digest(snapshot / item["path"], item) != item["blob"]:
            raise ValueError(f"{snapshot / item['path']} content does not hash to the pinned {item['blob']}")
    weights = next(item for item in pin["files"] if item["path"] == WEIGHTS_FILE)
    if not weights["lfs"]:
        raise ValueError(f"pinned {WEIGHTS_FILE} has no sha256 blob")
    return ClipWeights(path, weights["blob"], PINNED_REF)


@lru_cache(maxsize=None)
def resolve_clip_weights(value: str | Path | None = PINNED_REF) -> ClipWeights | None:
    return _resolve_uncached(value)


def weights_path() -> Path:
    return resolve_clip_weights().path
