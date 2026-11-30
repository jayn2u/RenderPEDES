from __future__ import annotations

import json
from pathlib import Path

from .fingerprint import StaleError, sha256_file, write_identical_or_new


def kept_files(filter_log: Path) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {}
    for line in Path(filter_log).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["keep"]:
            result.setdefault(row["id"], []).append(row["file"])
    return {pid: sorted(files) for pid, files in sorted(result.items())}


def build_records(kept: dict[int, list[str]], captions: dict[str, list[str]], min_captions: int = 1) -> list[dict]:
    records = []
    for pid, files in sorted(kept.items()):
        for file in files:
            texts = captions.get(file, [])
            if len(texts) >= min_captions:
                records.append({"id": pid, "file_path": file, "captions": texts, "split": "train"})
    return records


def agreement_pairs(specs: list[dict], records: list[dict]):
    by_id = {spec["id"]: spec for spec in specs}
    for record in records:
        for caption in record["captions"]:
            yield by_id[record["id"]], caption


def kept_records(kept: dict[int, list[str]]) -> list[dict]:
    return [{"id": pid, "file_path": file, "captions": [], "split": "train"} for pid, files in sorted(kept.items()) for file in files]


def export_split_images(manifest: dict, split: str, kept: dict[int, list[str]], specs: list[dict], crop_dir: Path, out_dir: Path) -> dict:
    import shutil

    out_dir = Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    by_id = {spec["id"]: spec for spec in specs}
    ids = manifest[f"{split}_ids"]
    files = []
    for pid in ids:
        for file in kept.get(pid, []):
            files.append({"id": pid, "file_path": file})
    unexpected = sorted({path.name for path in (out_dir / "crops").iterdir()} - {item["file_path"] for item in files})
    if unexpected:
        raise StaleError(f"{out_dir / 'crops'} contains files outside the {split} split (first: {unexpected[0]}); the export is stale")
    for item in files:
        source, target = Path(crop_dir) / item["file_path"], out_dir / "crops" / item["file_path"]
        if target.exists():
            if sha256_file(target) != sha256_file(source):
                raise StaleError(f"Exported crop {target} differs from {source}; the export is stale")
        else:
            shutil.copy2(source, target)
    index = {"protocol": manifest["protocol"], "split": split, "ids": len(ids), "images": len(files), "files": files,
             "specs": [by_id[pid] for pid in ids]}
    write_identical_or_new(out_dir / f"{split}_index.json", json.dumps(index, ensure_ascii=False, indent=1) + "\n", f"{split} index")
    return {key: index[key] for key in ("protocol", "split", "ids", "images")}
