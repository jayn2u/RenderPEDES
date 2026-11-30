from __future__ import annotations

import json
from pathlib import Path

from .caption import CAPTIONER
from .clip import CLIP
from .fingerprint import StaleError, crop_manifest_sha, sha256_file
from .filter import DETECTOR, POSE
from .generate import GENERATORS

READY_NAME = "READY_FOR_REVIEW"
APPROVED_NAME = "TRAIN_APPROVED"
GENERATOR = "z-image-turbo"
DATA_PATHS = {"split": "split_sha256", "kept_annotation": "kept_annotation_sha256", "raw_annotation": "raw_annotation_sha256",
              "agreement": "agreement_sha256", "train_annotation": "train_annotation_sha256"}
READY_REQUIRED = ("split_sha256", "kept_annotation_sha256", "raw_annotation_sha256", "agreement_sha256", "crop_manifest_sha256")
REQUIRED_APPROVAL = (*READY_REQUIRED, "ready_sha256")


def read_kv(path) -> dict:
    path = Path(path)
    result = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if "=" not in line:
            raise StaleError(f"{path}:{number} is not key=value")
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if key in result:
            raise StaleError(f"{path}:{number} duplicates key {key}")
        result[key] = value
    return result


def ref(pair) -> str:
    return f"{pair[0]}@{pair[1]}"


def ready_record(*, summary, split, kept, raw, agreement, train_annotation, crops, v6_sha: str, dropped_identities: int, dropped_images: int) -> dict:
    return {
        "stats_summary": str(summary),
        "split": str(split),
        "split_sha256": sha256_file(split),
        "v6_sha": v6_sha,
        "generator": ref(GENERATORS[GENERATOR]),
        "detector": ref(DETECTOR),
        "pose": ref(POSE),
        "captioner": ref(CAPTIONER),
        "clip": ref(CLIP),
        "kept_annotation": str(kept),
        "kept_annotation_sha256": sha256_file(kept),
        "raw_annotation": str(raw),
        "raw_annotation_sha256": sha256_file(raw),
        "train_annotation": str(train_annotation),
        "train_annotation_sha256": sha256_file(train_annotation),
        "dropped_identities": str(dropped_identities),
        "dropped_images": str(dropped_images),
        "agreement": str(agreement),
        "agreement_sha256": sha256_file(agreement),
        "crops": str(crops),
        "crop_manifest_sha256": crop_manifest_sha(crops),
    }


def write_ready(path, **kwargs) -> dict:
    path = Path(path)
    record = ready_record(**kwargs)
    text = "".join(f"{key}={value}\n" for key, value in record.items())
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise StaleError(f"Refusing to overwrite differing {path}; data changed after review was requested")
    path.write_text(text, encoding="utf-8")
    return record


def verify_approval(ready, approved, **kwargs) -> str:
    return check_approval(ready, approved, **kwargs)[0]


def check_approval(ready, approved, *, split, kept, raw, agreement, crops, train_annotation=None, require_approval: bool = True,
                   expect_crop_manifest: str | None = None) -> tuple[str, str]:
    ready, approved = Path(ready), Path(approved)
    if not ready.is_file():
        raise StaleError(f"Missing {ready}; the review stage must write it before training")
    recorded = read_kv(ready)
    for key, pair in (("generator", GENERATORS[GENERATOR]), ("detector", DETECTOR), ("pose", POSE), ("captioner", CAPTIONER), ("clip", CLIP)):
        if recorded.get(key) != ref(pair):
            raise StaleError(f"{ready} has stale {key} reference")
    if not recorded.get("v6_sha"):
        raise StaleError(f"{ready} is missing v6_sha")
    current = {"split_sha256": split, "kept_annotation_sha256": kept, "raw_annotation_sha256": raw, "agreement_sha256": agreement}
    if train_annotation is not None:
        current["train_annotation_sha256"] = train_annotation
    for key in READY_REQUIRED:
        if key not in recorded:
            raise StaleError(f"{ready} is missing {key}")
    for key, path in current.items():
        if key not in recorded:
            raise StaleError(f"{ready} does not record {key}")
        if sha256_file(path) != recorded[key]:
            raise StaleError(f"{key} mismatch: {path} changed since {ready.name} was written")
    manifest = crop_manifest_sha(crops)
    if manifest != recorded["crop_manifest_sha256"]:
        raise StaleError(f"crop_manifest_sha256 mismatch: {crops} changed since {ready.name} was written")
    if expect_crop_manifest is not None and manifest != expect_crop_manifest:
        raise StaleError(f"crop_manifest_sha256 mismatch: {crops} changed since the gate computed {expect_crop_manifest}")
    if "train_annotation_sha256" in recorded and train_annotation is None:
        raise StaleError("train annotation path is required to verify train_annotation_sha256")
    if not approved.is_file():
        if require_approval:
            raise StaleError(f"Missing {approved}; training is not approved")
        return "absent", manifest
    granted = read_kv(approved)
    ready_sha = sha256_file(ready)
    if granted.get("ready_sha256") != ready_sha:
        raise StaleError(f"{approved.name} is stale: ready_sha256 {granted.get('ready_sha256')} != {ready_sha} for {ready.name}")
    expected = {key: recorded[key] for key in recorded if key.endswith("_sha256")}
    expected["ready_sha256"] = ready_sha
    for key in sorted(expected):
        if key not in granted:
            raise StaleError(f"{approved.name} is missing {key}")
        if granted[key] != expected[key]:
            raise StaleError(f"{approved.name} is stale: {key} {granted[key]} != {expected[key]} in {ready.name}")
    return "approved", manifest


def dropped_counts(report: str | Path) -> tuple[int, int]:
    data = json.loads(Path(report).read_text(encoding="utf-8"))
    return int(data["dropped_identities"]), int(data["dropped_images"])
