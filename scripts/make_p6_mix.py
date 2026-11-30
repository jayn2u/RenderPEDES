import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(message):
    print(f"FAIL {message}", file=sys.stderr)
    raise SystemExit(1)


def load(name, annotation, expected, split_path, split_expected):
    for path, want in ((annotation, expected), (split_path, split_expected)):
        got = digest(path)
        if got != want:
            fail(f"{name}: {path} sha256 {got} != {want}")
    records = json.loads(annotation.read_text())
    split = json.loads(split_path.read_text())
    ids = {k: set(split[f"{k}_ids"]) for k in ("train", "val", "test")}
    for r in records:
        if not isinstance(r.get("id"), int) or isinstance(r.get("id"), bool):
            fail(f"{name}: non-integer id {r.get('id')!r}")
        if r.get("split") not in ids:
            fail(f"{name}: bad split {r.get('split')!r}")
        if r["id"] not in ids[r["split"]]:
            fail(f"{name}: id {r['id']} not in {r['split']}_ids of {split_path}")
        fp = r.get("file_path")
        if not isinstance(fp, str) or not fp or fp.startswith("/") or ".." in Path(fp).parts:
            fail(f"{name}: bad file_path {fp!r}")
    return records


def counts(records):
    out = {}
    for r in records:
        out[r["split"]] = out.get(r["split"], 0) + 1
    return {k: out.get(k, 0) for k in ("train", "val", "test")}


def link(path, target):
    if path.is_symlink():
        if os.readlink(path) != str(target):
            fail(f"{path} points to {os.readlink(path)}, expected {target}")
        return
    if path.exists():
        fail(f"{path} exists and is not a symlink")
    path.symlink_to(target, target_is_directory=True)


def write_once(path, text):
    if path.exists():
        if path.read_text() != text:
            fail(f"{path} exists with different content")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synth", type=Path, required=True)
    p.add_argument("--synth-sha256", required=True)
    p.add_argument("--synth-split", type=Path, required=True)
    p.add_argument("--synth-split-sha256", required=True)
    p.add_argument("--synth-images", type=Path, required=True)
    p.add_argument("--gen", type=Path, required=True)
    p.add_argument("--gen-sha256", required=True)
    p.add_argument("--gen-split", type=Path, required=True)
    p.add_argument("--gen-split-sha256", required=True)
    p.add_argument("--gen-images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    synth = load("synth622", a.synth, a.synth_sha256, a.synth_split, a.synth_split_sha256)
    gen = load("gen622", a.gen, a.gen_sha256, a.gen_split, a.gen_split_sha256)
    for root in (a.synth_images, a.gen_images):
        if not root.is_dir():
            fail(f"missing image root {root}")
    offset = max(r["id"] for r in synth) + 1

    a.out.mkdir(parents=True, exist_ok=True)
    images = a.out / "images"
    images.mkdir(exist_ok=True)
    link(images / "synth", a.synth_images)
    link(images / "gen", a.gen_images)

    mixed = [{**r, "file_path": f"synth/{r['file_path']}"} for r in synth]
    mixed += [{**r, "id": r["id"] + offset, "file_path": f"gen/{r['file_path']}"} for r in gen]
    if len({r["id"] for r in mixed}) != len({r["id"] for r in synth}) + len({r["id"] for r in gen}):
        fail("identity collision after offset")

    annotation = a.out / "p6_mix_622.json"
    write_once(annotation, json.dumps(mixed, ensure_ascii=False) + "\n")
    manifest = {
        "protocol": "p6_mix_synth622_gen622",
        "annotation": str(annotation),
        "annotation_sha256": digest(annotation),
        "image_root": str(images),
        "image_links": {"synth": str(a.synth_images), "gen": str(a.gen_images)},
        "gen_id_offset": offset,
        "counts": {"synth622": counts(synth), "gen622": counts(gen), "mixed": counts(mixed)},
        "identities": {"synth622": len({r["id"] for r in synth}), "gen622": len({r["id"] for r in gen})},
        "sources": {
            "synth622": {"annotation": str(a.synth), "sha256": a.synth_sha256, "split": str(a.synth_split), "split_sha256": a.synth_split_sha256},
            "gen622": {"annotation": str(a.gen), "sha256": a.gen_sha256, "split": str(a.gen_split), "split_sha256": a.gen_split_sha256},
        },
    }
    write_once(a.out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"annotation": str(annotation), "sha256": manifest["annotation_sha256"], "counts": manifest["counts"]["mixed"], "offset": offset}))


if __name__ == "__main__":
    main()
