"""Assembling the published dataset from the intermediate JSONL.

Two files, deliberately: a CUHK-PEDES-shaped JSON that existing loaders read
unchanged, and a sidecar holding everything those loaders must not see. See
docs/adr/0002-cuhk-pedes-shaped-output-with-sidecar.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from .store import CaptionStore

#: The exact keys CUHK-PEDES's reid_raw.json carries, in its order.
PUBLISHED_KEYS = ("split", "captions", "file_path", "id")

SIDECAR_KEYS = (
    "file_path", "scene", "camera", "frame", "personas", "raw",
    "model", "prompt_version", "upscale", "think", "generated_at",
)


def build(store: CaptionStore, out_dir: Path) -> dict[str, int]:
    """Write the published JSON and its sidecar. Regenerates both from scratch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = store.read()

    # A crop may appear twice if a run was killed after writing and before the skip
    # set was rebuilt. Last write wins.
    latest = {record["file_path"]: record for record in records}
    ordered = sorted(latest.values(), key=lambda r: (r["identity"], r["file_path"]))

    published = [
        {"split": r["split"], "captions": r["captions"], "file_path": r["file_path"], "id": r["identity"]}
        for r in ordered
    ]
    published_path = out_dir / "randperson_reid_raw.json"
    published_path.write_text(json.dumps(published, ensure_ascii=False, indent=2))

    sidecar_path = out_dir / "randperson_meta.jsonl"
    with sidecar_path.open("w") as handle:
        for r in ordered:
            handle.write(json.dumps({k: r[k] for k in SIDECAR_KEYS}, ensure_ascii=False) + "\n")

    counts = {"images": len(published), "captions": sum(len(r["captions"]) for r in published)}
    for split in ("train", "val", "test"):
        counts[split] = sum(1 for r in published if r["split"] == split)
    counts["identities"] = len({r["id"] for r in published})
    counts["duplicates_collapsed"] = len(records) - len(latest)
    return counts
