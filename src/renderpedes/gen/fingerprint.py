from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


class StaleError(RuntimeError):
    pass


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def sha256_file(path) -> str:
    path = Path(path)
    if not path.is_file():
        raise StaleError(f"Missing input file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_files(path: Path) -> list[Path]:
    files = []
    for directory, names, filenames in os.walk(path, followlinks=False):
        names[:] = [name for name in names if name != "__pycache__"]
        for name in (*names, *filenames):
            if os.path.islink(os.path.join(directory, name)):
                raise StaleError(f"Symlink under {path}: {os.path.join(directory, name)}")
        files.extend(Path(directory, name) for name in filenames)
    return [file for file in files if file.is_file() and "__pycache__" not in file.parts]


def sha256_dir(path) -> str:
    path = Path(path)
    if not path.is_dir():
        raise StaleError(f"Missing input directory: {path}")
    entries = {str(file.relative_to(path)): sha256_file(file) for file in sorted(_tree_files(path))}
    return canonical_sha(entries)


def _raise(error: OSError):
    raise error


def crop_manifest_sha(path) -> str:
    path = Path(path)
    if not path.is_dir():
        raise StaleError(f"Missing crop directory: {path}")
    files = []
    for directory, names, filenames in os.walk(path, onerror=_raise, followlinks=False):
        for name in (*names, *filenames):
            entry = Path(directory, name)
            if name == "__pycache__":
                raise StaleError(f"Refusing __pycache__ under {path}: {entry}")
            if entry.is_symlink():
                raise StaleError(f"Symlink under {path}: {entry}")
        files.extend(Path(directory, name) for name in filenames)
    lines = sorted((file.relative_to(path).as_posix(), sha256_file(file)) for file in files if file.is_file())
    if not lines:
        raise StaleError(f"No crop files under {path}")
    return hashlib.sha256("".join(f"{digest}  {name}\n" for name, digest in lines).encode("utf-8")).hexdigest()


def fingerprint(files: dict | None = None, dirs: dict | None = None, values: dict | None = None) -> str:
    return canonical_sha({
        "files": {name: sha256_file(path) for name, path in (files or {}).items()},
        "dirs": {name: sha256_dir(path) for name, path in (dirs or {}).items()},
        "values": dict(values or {}),
    })


def output_shas(outputs: dict | None) -> dict:
    return {name: sha256_file(path) for name, path in (outputs or {}).items()}


def marker_state(path, fp: str, outputs: dict | None = None, require_recorded: bool = False) -> str:
    path = Path(path)
    if not path.is_file():
        if require_recorded and outputs:
            raise StaleError(f"Missing marker {path} for existing outputs {', '.join(outputs)}; remove the outputs to rebuild")
        return "absent"
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise StaleError(f"Unreadable marker {path}: {error}") from error
    if not isinstance(marker, dict) or "fingerprint" not in marker:
        raise StaleError(f"Marker {path} has no fingerprint; delete it to rebuild its outputs")
    if marker["fingerprint"] != fp:
        raise StaleError(f"Stale marker {path}: stored fingerprint {marker['fingerprint']} != current {fp}; inputs changed, delete the marker and its outputs to rebuild")
    recorded = marker.get("outputs", {})
    for name, path_ in (outputs or {}).items():
        if require_recorded and name not in recorded:
            raise StaleError(f"Output {name} ({path_}) is not recorded in marker {path}; remove it to rebuild")
        if name in recorded and recorded[name] != sha256_file(path_):
            raise StaleError(f"Output {name} ({path_}) changed since marker {path} was written")
    return "match"


def write_marker(path, fp: str, outputs: dict | None = None, detail: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"fingerprint": fp, "outputs": output_shas(outputs), "detail": detail or {}}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ensure_marker(path, fp: str) -> str:
    state = marker_state(path, fp)
    if state == "absent":
        write_marker(path, fp)
    return state


def write_identical_or_new(path, text: str, label: str = "file") -> None:
    path = Path(path)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise StaleError(f"Refusing to overwrite differing {label}: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def check_meta(path, fp: str, has_rows: bool, label: str) -> None:
    path = Path(path)
    if not path.is_file():
        if has_rows:
            raise StaleError(f"{label}: existing results without a fingerprint ({path}); delete them to rebuild")
        write_marker(path, fp)
        return
    marker_state(path, fp)
