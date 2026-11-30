from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from fnmatch import fnmatch
from pathlib import Path

from .fingerprint import StaleError, canonical_sha

PINS_PATH = Path(__file__).with_name("model_pins.json")
BLOCK = 1 << 20
BLOB_PATTERNS = {True: re.compile(r"[0-9a-f]{64}"), False: re.compile(r"[0-9a-f]{40}")}


def pinned_models() -> list[tuple[str, str, list[str] | None]]:
    from .caption import CAPTIONER
    from .clip import CLIP, WEIGHTS_FILE
    from .filter import DETECTOR, POSE
    from .generate import FLUX_PATTERNS, GENERATORS

    return [(*GENERATORS["z-image-turbo"], None), (*GENERATORS["flux-schnell"], FLUX_PATTERNS), (*DETECTOR, None), (*POSE, None), (*CAPTIONER, None), (*CLIP, [WEIGHTS_FILE, "*.json"])]


def _lfs_sha(lfs) -> str | None:
    if lfs is None:
        return None
    return lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256


def build_pin(api, repo: str, revision: str, patterns: list[str] | None = None) -> dict:
    files = []
    for entry in api.list_repo_tree(repo, revision=revision, recursive=True, expand=True):
        if getattr(entry, "blob_id", None) is None:
            continue
        if patterns is not None and not any(fnmatch(entry.path, pattern) for pattern in patterns):
            continue
        sha = _lfs_sha(getattr(entry, "lfs", None))
        files.append({"path": entry.path, "size": entry.size, "blob": sha or entry.blob_id, "lfs": sha is not None})
    if not files:
        raise ValueError(f"{repo}@{revision} has no files to pin")
    return {"revision": revision, "patterns": patterns, "files": sorted(files, key=lambda item: item["path"])}


def build_pins(api, models=None) -> dict:
    return {repo: build_pin(api, repo, revision, patterns) for repo, revision, patterns in (models or pinned_models())}


def load_pins(path=PINS_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hub_cache() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def snapshot_dir(cache, repo: str, revision: str) -> Path:
    return Path(cache) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def _now() -> int:
    return time.time_ns()


def _pin(pins: dict, repo: str, revision: str) -> dict:
    pin = pins.get(repo)
    if pin is None:
        raise StaleError(f"no pinned file list for {repo}")
    if pin["revision"] != revision:
        raise StaleError(f"pinned file list for {repo} is at {pin['revision']}, not {revision}")
    return pin


def valid_blob(item: dict) -> bool:
    return isinstance(item.get("blob"), str) and BLOB_PATTERNS[bool(item["lfs"])].fullmatch(item["blob"]) is not None


def check_snapshot(repo: str, revision: str, cache=None, pins: dict | None = None) -> list[str]:
    pin = _pin(load_pins() if pins is None else pins, repo, revision)
    snapshot = snapshot_dir(hub_cache() if cache is None else cache, repo, revision)
    problems = []
    pinned_paths = {item["path"] for item in pin["files"]}
    suffixes = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".msgpack", ".h5")
    if snapshot.is_dir():
        for path in snapshot.rglob("*"):
            relative = path.relative_to(snapshot).as_posix()
            if not path.is_file() or relative in pinned_paths:
                continue
            if not path.name.endswith(suffixes):
                continue
            if pin["patterns"] is None or any(fnmatch(relative, pattern) for pattern in pin["patterns"]):
                problems.append(f"{relative} is an unpinned weight file")
    for item in pin["files"]:
        path = snapshot / item["path"]
        if not valid_blob(item):
            problems.append(f"{item['path']} pinned blob is not {64 if item['lfs'] else 40} lowercase hex characters (masked or corrupt pin)")
        elif not path.is_symlink():
            problems.append(f"{item['path']} missing")
        elif Path(os.readlink(path)).name != item["blob"]:
            problems.append(f"{item['path']} blob {Path(os.readlink(path)).name} is not the pinned {item['blob']}")
        elif path.resolve() != (snapshot.parents[1] / "blobs" / item["blob"]).resolve():
            problems.append(f"{item['path']} links to {path.resolve()}, outside {snapshot.parents[1] / 'blobs'}")
        elif not path.is_file() or path.stat().st_size != item["size"]:
            problems.append(f"{item['path']} size differs from the pinned {item['size']}")
    return problems


def _digest(path: Path, item: dict) -> str:
    digest = hashlib.sha256() if item["lfs"] else hashlib.sha1(f"blob {item['size']}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _stats(snapshot: Path, pin: dict) -> dict:
    stats = {}
    for item in pin["files"]:
        stat = (snapshot / item["path"]).stat()
        stats[item["path"]] = [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return stats


def _read_marker(marker: Path):
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _racy(stats: dict, written_ns: int) -> bool:
    threshold = written_ns - 2_000_000_000
    return any(values[2] >= threshold or values[3] >= threshold
               for values in stats.values())


def verify_snapshot(repo: str, revision: str, marker_dir, cache=None, pins: dict | None = None) -> list[str]:
    pins = load_pins() if pins is None else pins
    cache = hub_cache() if cache is None else cache
    problems = check_snapshot(repo, revision, cache, pins)
    if problems:
        return problems
    pin = _pin(pins, repo, revision)
    snapshot = snapshot_dir(cache, repo, revision)
    stats = _stats(snapshot, pin)
    marker = Path(marker_dir) / f"{repo.replace('/', '--')}@{revision}.json"
    old = _read_marker(marker)
    if old is not None and old.get("repo") == repo and old.get("revision") == revision and old.get("pin_sha256") == canonical_sha(pin):
        written_ns = old.get("written_ns", marker.stat().st_mtime_ns)
        if old.get("stats") == stats and not _racy(stats, written_ns):
            return []
    for item in pin["files"]:
        if _digest(snapshot / item["path"], item) != item["blob"]:
            problems.append(f"{item['path']} content does not hash to the pinned {item['blob']}")
    after = _stats(snapshot, pin)
    if after != stats:
        marker.unlink(missing_ok=True)
        problems.append("file changed while it was verified")
        return problems
    if problems:
        marker.unlink(missing_ok=True)
        return problems
    written_ns = _now()
    if _racy(after, written_ns):
        return []
    record = {"repo": repo, "revision": revision, "pin_sha256": canonical_sha(pin), "stats": after, "written_ns": written_ns}
    marker.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=marker.parent, prefix=f".{marker.name}.")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, marker)
    return []


def ensure_model(repo: str, revision: str, cache=None, pins: dict | None = None) -> None:
    problems = check_snapshot(repo, revision, cache, pins)
    if problems:
        raise StaleError(f"{repo}@{revision} is incomplete ({len(problems)} problems, first: {problems[0]})")
