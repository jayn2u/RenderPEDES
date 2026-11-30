import argparse
import fcntl
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

PROTOCOL = "gen622-identity-split-v1"
LOCK_NAME = ".make_gen622_split.lock"


def load_base():
    spec = importlib.util.spec_from_file_location("make_synth622_split_base", Path(__file__).with_name("make_synth622_split.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PROTOCOL = PROTOCOL
    return module


def apply_split(split, captioned, out_annotation, kept):
    split_path = Path(split)
    destination = Path(out_annotation)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / LOCK_NAME).open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        base = load_base()
        manifest = json.loads(split_path.read_text(encoding="utf-8"))
        base.validate_manifest(manifest)
        if base.sha256_bytes(Path(kept).read_bytes()) != manifest["source_annotation_sha256"]:
            raise ValueError(f"Kept annotation {kept} does not match the split manifest source_annotation_sha256")
        kept_images = {(record["id"], record["file_path"]) for record in base.load_records(kept)}
        records = base.load_records(captioned)
        assignment = {pid: name for name in base.SPLITS for pid in manifest[f"{name}_ids"]}
        unknown = sorted({record["id"] for record in records} - set(assignment))
        if unknown:
            raise ValueError(f"Captioned annotation has identities outside the split manifest: {unknown[:5]}")
        foreign = sorted({record["file_path"] for record in records if (record["id"], record["file_path"]) not in kept_images})
        if foreign:
            raise ValueError(f"Captioned annotation has images outside the kept annotation: {foreign[:5]}")
        output = [dict(record, split=assignment[record["id"]]) for record in records if record["captions"]]
        dropped_identities = len(set(assignment) - {record["id"] for record in output})
        dropped_images = len(kept_images) - len(output)
        text = base.encode_json(output)
        if destination.exists():
            if destination.read_bytes() != text:
                raise ValueError(f"Refusing to overwrite differing captioned split annotation: {destination}")
        else:
            fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(text)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        if dropped_identities or dropped_images:
            print(f"WARNING dropped {dropped_identities} identities with zero captioned images and {dropped_images} images without captions", file=sys.stderr)
        return {"dropped_identities": dropped_identities, "dropped_images": dropped_images, "counts": base.split_counts(output)}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--apply"]:
        parser = argparse.ArgumentParser(description="Apply the gen622 identity split to a captioned annotation.")
        parser.add_argument("--apply", nargs=4, metavar=("SPLIT", "CAPTIONED", "OUT_ANNOTATION", "KEPT"), required=True)
        args = parser.parse_args(argv)
        try:
            print(json.dumps(apply_split(*args.apply)))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return 0
    return load_base().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
