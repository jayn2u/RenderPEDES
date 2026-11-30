import os
from pathlib import Path


def repository_root() -> Path:
    root = os.environ.get("RENDERPEDES_ROOT") or os.environ.get("SYNTHPEDES_ROOT")
    return Path(root) if root else Path(__file__).resolve().parents[2]
