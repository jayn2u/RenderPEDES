import argparse
import hashlib
import json
import math
import random
from pathlib import Path


SEED = 622
RATIOS = {"train": 0.6, "val": 0.2, "test": 0.2}
SPLITS = ("train", "val", "test")
PROTOCOL = "synth622-identity-split-v1"


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _reject_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def load_records(source):
    try:
        value = json.loads(Path(source).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"Unable to read source annotation: {source}: {error}") from error
    if not isinstance(value, list):
        raise ValueError("Source annotation must be a JSON list")
    for index, record in enumerate(value):
        if not isinstance(record, dict):
            raise ValueError(f"Annotation record {index} must be an object")
        pid = record.get("id")
        if isinstance(pid, bool) or not isinstance(pid, int):
            raise ValueError(f"Annotation record {index} must have an integer id")
        captions = record.get("captions")
        if not isinstance(captions, list) or any(not isinstance(caption, str) for caption in captions):
            raise ValueError(f"Annotation record {index} must have a list of string captions")
        if "split" not in record:
            raise ValueError(f"Annotation record {index} is missing split")
    if not value:
        raise ValueError("Source annotation must not be empty")
    return value


def split_counts(records):
    return {
        split: {
            "ids": len({record["id"] for record in records if record["split"] == split}),
            "images": sum(record["split"] == split for record in records),
            "captions": sum(len(record["captions"]) for record in records if record["split"] == split),
        }
        for split in SPLITS
    }


def allocation_sizes(size):
    exact = [size * RATIOS[split] for split in SPLITS]
    counts = [math.floor(value) for value in exact]
    remaining = size - sum(counts)
    order = sorted(range(len(SPLITS)), key=lambda index: (exact[index] - counts[index], -index), reverse=True)
    for index in order[:remaining]:
        counts[index] += 1
    return dict(zip(SPLITS, counts))


def assign_ids(records, seed=SEED):
    ids = sorted({record["id"] for record in records})
    if not ids:
        raise ValueError("Source annotation contains no identity ids")
    shuffled = ids.copy()
    random.Random(seed).shuffle(shuffled)
    sizes = allocation_sizes(len(shuffled))
    result = {}
    offset = 0
    for split in SPLITS:
        result[split] = sorted(shuffled[offset:offset + sizes[split]])
        offset += sizes[split]
    return result


def materialized_records(records, split_ids):
    assignment = {}
    for split in SPLITS:
        for pid in split_ids[split]:
            if pid in assignment:
                raise ValueError(f"Identity occurs in multiple split lists: {pid}")
            assignment[pid] = split
    source_ids = {record["id"] for record in records}
    if source_ids != set(assignment):
        raise ValueError("Split identity lists must cover every source identity exactly once")
    return [dict(record, split=assignment[record["id"]]) for record in records]


def validate_manifest(manifest, records=None):
    if not isinstance(manifest, dict):
        raise ValueError("Split manifest must be a JSON object")
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Unsupported split manifest protocol")
    if manifest.get("seed") != SEED:
        raise ValueError(f"Split manifest seed must be {SEED}")
    if manifest.get("ratios") != RATIOS:
        raise ValueError("Split manifest ratios do not match the Synth622 protocol")
    for key in ("source_annotation_sha256", "annotation_sha256"):
        digest = manifest.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"Split manifest has an invalid {key}")
    for split in SPLITS:
        values = manifest.get(f"{split}_ids")
        if not isinstance(values, list) or any(isinstance(pid, bool) or not isinstance(pid, int) for pid in values):
            raise ValueError(f"Split manifest {split}_ids must be a list of integer ids")
        if values != sorted(set(values)):
            raise ValueError(f"Split manifest {split}_ids must be sorted and unique")
    all_ids = [pid for split in SPLITS for pid in manifest[f"{split}_ids"]]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Split manifest identity lists overlap")
    counts = manifest.get("counts")
    if not isinstance(counts, dict) or set(counts) != set(SPLITS):
        raise ValueError("Split manifest counts must contain train, val and test")
    for split in SPLITS:
        entry = counts.get(split)
        if not isinstance(entry, dict) or set(entry) != {"ids", "images", "captions"}:
            raise ValueError(f"Split manifest counts for {split} are malformed")
        if any(isinstance(entry[key], bool) or not isinstance(entry[key], int) or entry[key] < 0 for key in entry):
            raise ValueError(f"Split manifest counts for {split} must be nonnegative integers")
    if records is not None:
        source_ids = {record["id"] for record in records}
        if set(all_ids) != source_ids:
            raise ValueError("Split manifest identity lists do not match source annotation ids")
        expected_ids = assign_ids(records, seed=manifest["seed"])
        if any(manifest[f"{split}_ids"] != expected_ids[split] for split in SPLITS):
            raise ValueError("Split manifest identity lists do not match the deterministic assignment")
        output_records = materialized_records(records, {split: manifest[f"{split}_ids"] for split in SPLITS})
        if split_counts(output_records) != counts:
            raise ValueError("Split manifest counts do not match the source annotation")
        return output_records
    return None


def build_manifest(source_bytes, records):
    split_ids = assign_ids(records)
    output_records = materialized_records(records, split_ids)
    output_bytes = encode_json(output_records)
    manifest = {
        "protocol": PROTOCOL,
        "seed": SEED,
        "ratios": RATIOS,
        "train_ids": split_ids["train"],
        "val_ids": split_ids["val"],
        "test_ids": split_ids["test"],
        "source_annotation_sha256": sha256_bytes(source_bytes),
        "annotation_sha256": sha256_bytes(output_bytes),
        "counts": split_counts(output_records),
    }
    validate_manifest(manifest, records)
    return manifest


def write_identical_or_new(path, content, label):
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to overwrite differing {label}: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if path.read_bytes() != content:
        raise ValueError(f"Written {label} does not match expected bytes: {path}")


def write_split(source, out_split):
    source, out_split = Path(source), Path(out_split)
    if source.resolve() == out_split.resolve():
        raise ValueError("Source annotation and split manifest paths must differ")
    source_bytes = source.read_bytes()
    records = load_records(source)
    manifest = build_manifest(source_bytes, records)
    content = encode_json(manifest)
    write_identical_or_new(out_split, content, "split manifest")
    if sha256_bytes(source.read_bytes()) != manifest["source_annotation_sha256"]:
        raise ValueError("Source annotation sha256 changed while writing the split")
    if sha256_bytes(encode_json(validate_manifest(json.loads(content), records))) != manifest["annotation_sha256"]:
        raise ValueError("Materialized annotation sha256 does not match the split manifest")
    return manifest


def materialize(source, split, out_annotation):
    source, split, out_annotation = Path(source), Path(split), Path(out_annotation)
    if out_annotation.resolve() in {source.resolve(), split.resolve()}:
        raise ValueError("Output annotation path must differ from source and split manifest")
    source_bytes = source.read_bytes()
    split_bytes = split.read_bytes()
    records = load_records(source)
    try:
        manifest = json.loads(split_bytes.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"Unable to read split manifest: {split}: {error}") from error
    output_records = validate_manifest(manifest, records)
    if sha256_bytes(source_bytes) != manifest["source_annotation_sha256"]:
        raise ValueError("Source annotation sha256 does not match split manifest")
    output_bytes = encode_json(output_records)
    if sha256_bytes(output_bytes) != manifest["annotation_sha256"]:
        raise ValueError("Materialized annotation sha256 does not match split manifest")
    write_identical_or_new(out_annotation, output_bytes, "materialized annotation")
    if sha256_bytes(source.read_bytes()) != manifest["source_annotation_sha256"]:
        raise ValueError("Source annotation sha256 changed while materializing")
    if sha256_bytes(out_annotation.read_bytes()) != manifest["annotation_sha256"]:
        raise ValueError("Output annotation sha256 does not match split manifest")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create and materialize the deterministic Synth622 identity split.")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write-split", nargs=2, metavar=("SOURCE", "OUT_SPLIT"))
    actions.add_argument("--materialize", nargs=3, metavar=("SOURCE", "SPLIT", "OUT_ANNOTATION"))
    args = parser.parse_args(argv)
    try:
        if args.write_split:
            write_split(*args.write_split)
        else:
            materialize(*args.materialize)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
