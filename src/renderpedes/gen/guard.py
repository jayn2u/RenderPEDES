from __future__ import annotations

import os
import sys
from pathlib import Path

from .fingerprint import StaleError
from .review import APPROVED_NAME, READY_NAME, read_kv, verify_approval

DEFAULT_GEN = "data/generated"


def _real(path) -> Path:
    return Path(os.path.realpath(os.path.expanduser(str(path))))


def _roots(env) -> list[Path]:
    roots = [_real(DEFAULT_GEN)]
    for name in ("RENDERPEDES_GEN", "GEN"):
        if env.get(name):
            roots.append(_real(env[name]))
    return roots


def _root_of(path: Path, roots) -> Path | None:
    for root in roots:
        if path == root or root in path.parents:
            return root
    return None


def is_gen622(annotations, image_root, env=os.environ) -> bool:
    roots = _roots(env)
    annotations, image_root = _real(annotations), _real(image_root)
    return (_root_of(annotations, roots) is not None or _root_of(image_root, roots) is not None
            or annotations.name.startswith("renderpedes_gen"))


def require_gen622_approval(annotations, image_root, env=os.environ) -> None:
    if not is_gen622(annotations, image_root, env):
        return
    roots = _roots(env)
    annotations, image_root = _real(annotations), _real(image_root)
    root = _root_of(annotations, roots) or _root_of(image_root, roots)
    if root is None:
        raise StaleError(f"{annotations} looks like gen622 data but is not under a GEN root ({', '.join(map(str, roots))})")
    ready = root / READY_NAME
    if not ready.is_file():
        raise StaleError(f"Missing {ready}; gen622 data cannot be trained on before review")
    recorded = read_kv(ready)
    for key in ("split", "kept_annotation", "raw_annotation", "agreement", "train_annotation", "crops"):
        if key not in recorded:
            raise StaleError(f"{ready} does not record {key}")
    verify_approval(ready, root / APPROVED_NAME, split=recorded["split"], kept=recorded["kept_annotation"], raw=recorded["raw_annotation"],
                    agreement=recorded["agreement"], crops=recorded["crops"], train_annotation=annotations)
    if annotations != _real(recorded["train_annotation"]):
        raise StaleError(f"Annotation {annotations} is not the approved train annotation {recorded['train_annotation']}")
    if image_root != _real(recorded["crops"]):
        raise StaleError(f"Image root {image_root} is not the approved crops {recorded['crops']}")


def approval_exit_code(annotations, image_root, env=os.environ) -> int | None:
    try:
        require_gen622_approval(annotations, image_root, env)
    except StaleError as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 2
    return None
