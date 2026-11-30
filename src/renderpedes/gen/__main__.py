from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .fingerprint import StaleError


def _pairs(items):
    pairs = {}
    for item in items or []:
        name, separator, value = item.partition("=")
        if not separator or not name:
            raise SystemExit(f"Expected name=value, got {item!r}")
        pairs[name] = value
    return pairs


def _dump(value, path: Path | None = None) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=1)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text + "\n", encoding="utf-8")
    print(text)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m renderpedes.gen", description="RenderPEDES-Gen: spec-driven photoreal person data.")
    commands = parser.add_subparsers(dest="command", required=True)
    specs = commands.add_parser("specs")
    specs.add_argument("--out", type=Path, required=True)
    specs.add_argument("--count", type=int, default=10000)
    specs.add_argument("--seed", type=int, default=None)
    specs.add_argument("--images-per-spec", type=int, default=2)
    generate = commands.add_parser("generate")
    generate.add_argument("--specs", type=Path, required=True)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--generator", default="z-image-turbo")
    generate.add_argument("--start", type=int, default=0)
    generate.add_argument("--end", type=int, default=None)
    generate.add_argument("--batch-size", type=int, default=4)
    generate.add_argument("--height", type=int, default=1024)
    generate.add_argument("--width", type=int, default=512)
    generate.add_argument("--stats", type=Path, default=None)
    generate.add_argument("--offload", action="store_true")
    generate.add_argument("--regenerate", action="store_true")
    filt = commands.add_parser("filter")
    filt.add_argument("--specs", type=Path, required=True)
    filt.add_argument("--out", type=Path, required=True)
    filt.add_argument("--batch-size", type=int, default=16)
    filt.add_argument("--stats", type=Path, default=None)
    caption = commands.add_parser("caption")
    caption.add_argument("--gen-dir", type=Path, required=True)
    caption.add_argument("--out", type=Path, required=True)
    caption.add_argument("--prompt-module", default="renderpedes.captioner_v5")
    caption.add_argument("--prompt-spec", default="V6")
    caption.add_argument("--batch-size", type=int, default=16)
    caption.add_argument("--limit-ids", type=int, default=None)
    caption.add_argument("--stats", type=Path, default=None)
    annotate = commands.add_parser("annotate")
    annotate.add_argument("--specs", type=Path, required=True)
    annotate.add_argument("--gen-dir", type=Path, required=True)
    annotate.add_argument("--captions", type=Path, required=True)
    annotate.add_argument("--out", type=Path, required=True)
    annotate.add_argument("--agreement", type=Path, required=True)
    kept = commands.add_parser("kept")
    kept.add_argument("--gen-dir", type=Path, required=True)
    kept.add_argument("--out", type=Path, required=True)
    total = commands.add_parser("specs-total")
    total.add_argument("--specs", type=Path, required=True)
    printer = commands.add_parser("fingerprint")
    printer.add_argument("--file", action="append", default=[])
    printer.add_argument("--dir", action="append", default=[])
    printer.add_argument("--value", action="append", default=[])
    printer.add_argument("--generator", default=None)
    for name in ("check", "write", "ensure"):
        marker = commands.add_parser(f"marker-{name}")
        marker.add_argument("--path", type=Path, required=True)
        marker.add_argument("--fingerprint", required=True)
        marker.add_argument("--output", action="append", default=[])
        if name == "check":
            marker.add_argument("--require-recorded", action="store_true")
    manifest = commands.add_parser("crop-manifest")
    manifest.add_argument("--dir", type=Path, required=True)
    commands.add_parser("clip-weights")
    model = commands.add_parser("model-check")
    model.add_argument("--repo", required=True)
    model.add_argument("--revision", required=True)
    model.add_argument("--marker-dir", type=Path, default=None)
    model.add_argument("--pins", type=Path, default=None)
    pins = commands.add_parser("model-pins")
    pins.add_argument("--out", type=Path, required=True)
    commands.add_parser("clip-ref")
    ready = commands.add_parser("review-write")
    ready.add_argument("--out", type=Path, required=True)
    ready.add_argument("--summary", type=Path, required=True)
    ready.add_argument("--split", type=Path, required=True)
    ready.add_argument("--kept", type=Path, required=True)
    ready.add_argument("--raw", type=Path, required=True)
    ready.add_argument("--agreement", type=Path, required=True)
    ready.add_argument("--train-annotation", type=Path, required=True)
    ready.add_argument("--crops", type=Path, required=True)
    ready.add_argument("--report", type=Path, required=True)
    ready.add_argument("--v6-sha", required=True)
    verify = commands.add_parser("review-verify")
    verify.add_argument("--ready", type=Path, required=True)
    verify.add_argument("--approved", type=Path, required=True)
    verify.add_argument("--split", type=Path, required=True)
    verify.add_argument("--kept", type=Path, required=True)
    verify.add_argument("--raw", type=Path, required=True)
    verify.add_argument("--agreement", type=Path, required=True)
    verify.add_argument("--train-annotation", type=Path, default=None)
    verify.add_argument("--crops", type=Path, required=True)
    verify.add_argument("--wait", action="store_true")
    verify.add_argument("--expect-crop-manifest", default=None)
    export = commands.add_parser("export-split")
    export.add_argument("--split-manifest", type=Path, required=True)
    export.add_argument("--split", default="val")
    export.add_argument("--specs", type=Path, required=True)
    export.add_argument("--gen-dir", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except (StaleError, ValueError, FileNotFoundError) as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 2


def _run(args, parser) -> int:
    if args.command == "specs":
        from .spec import DEFAULT_SEED, MAX_IMAGES_PER_SPEC, write_specs

        if not 1 <= args.images_per_spec <= MAX_IMAGES_PER_SPEC:
            parser.error(f"--images-per-spec must be in 1..{MAX_IMAGES_PER_SPEC}")
        payload = write_specs(args.out, args.count, DEFAULT_SEED if args.seed is None else args.seed, args.images_per_spec)
        _dump({"specs": len(payload["specs"]), "jobs": len(payload["jobs"]), "seed": payload["seed"], "version": payload["version"]})
    elif args.command == "generate":
        from .generate import generate as run

        _dump(run(args.specs, args.out, generator=args.generator, start=args.start, end=args.end, batch_size=args.batch_size,
                  height=args.height, width=args.width, offload=args.offload, regenerate=args.regenerate), args.stats)
    elif args.command == "filter":
        from .filter import run_filter

        _dump(run_filter(args.specs, args.out, batch_size=args.batch_size), args.stats)
    elif args.command == "caption":
        from .annotations import kept_files
        from .caption import run_captions

        kept = kept_files(args.gen_dir / "filter.jsonl")
        if args.limit_ids:
            kept = dict(list(kept.items())[:args.limit_ids])
        _dump(run_captions(kept, args.gen_dir / "crops", args.out, prompt_module=args.prompt_module,
                           prompt_spec=args.prompt_spec, batch_size=args.batch_size), args.stats)
    elif args.command == "annotate":
        from .agreement import agreement
        from .annotations import agreement_pairs, build_records, kept_files
        from .caption import collect_captions
        from .fingerprint import write_identical_or_new

        payload = json.loads(args.specs.read_text(encoding="utf-8"))
        records = build_records(kept_files(args.gen_dir / "filter.jsonl"), collect_captions(args.captions))
        write_identical_or_new(args.out, json.dumps(records, ensure_ascii=False, separators=(",", ":")) + "\n", "raw annotation")
        result = {"ids": len({record["id"] for record in records}), "images": len(records), "captions": sum(len(record["captions"]) for record in records),
                  "agreement": agreement(agreement_pairs(payload["specs"], records))}
        write_identical_or_new(args.agreement, json.dumps(result, ensure_ascii=False, indent=1) + "\n", "agreement")
        print(json.dumps({key: result[key] for key in ("ids", "images", "captions")}))
    elif args.command == "kept":
        from .annotations import kept_files, kept_records
        from .fingerprint import write_identical_or_new

        records = kept_records(kept_files(args.gen_dir / "filter.jsonl"))
        write_identical_or_new(args.out, json.dumps(records, ensure_ascii=False, separators=(",", ":")) + "\n", "kept annotation")
        _dump({"ids": len({record["id"] for record in records}), "images": len(records)})
    elif args.command == "specs-total":
        from .spec import total_images

        print(total_images(args.specs))
    elif args.command == "fingerprint":
        from .fingerprint import fingerprint
        from .generate import GENERATORS, STEPS

        values = _pairs(args.value)
        if args.generator:
            values.update(generator=args.generator, generator_repo=GENERATORS[args.generator][0], generator_revision=GENERATORS[args.generator][1],
                          generator_steps=str(STEPS[args.generator]))
        print(fingerprint(_pairs(args.file), _pairs(args.dir), values))
    elif args.command.startswith("marker-"):
        from .fingerprint import ensure_marker, marker_state, write_marker

        outputs = _pairs(args.output)
        if args.command == "marker-check":
            state = marker_state(args.path, args.fingerprint, outputs, require_recorded=args.require_recorded)
            return 0 if state == "match" else 1
        if args.command == "marker-ensure":
            ensure_marker(args.path, args.fingerprint)
        else:
            write_marker(args.path, args.fingerprint, outputs)
    elif args.command == "crop-manifest":
        from .fingerprint import crop_manifest_sha

        print(crop_manifest_sha(args.dir))
    elif args.command == "clip-weights":
        from .clip import weights_path

        print(weights_path())
    elif args.command == "model-check":
        from .models import PINS_PATH, check_snapshot, load_pins, verify_snapshot

        pins = load_pins(args.pins or PINS_PATH)
        try:
            if args.marker_dir is None:
                problems = check_snapshot(args.repo, args.revision, pins=pins)
            else:
                problems = verify_snapshot(args.repo, args.revision, args.marker_dir, pins=pins)
        except OSError as error:
            raise StaleError(f"cannot check {args.repo}@{args.revision}: {error}") from error
        if problems:
            print(f"NOT READY {args.repo}@{args.revision}: {len(problems)} problems, first: {problems[0]}", file=sys.stderr)
            return 1
        print(f"READY {args.repo}@{args.revision}")
    elif args.command == "model-pins":
        from huggingface_hub import HfApi

        from .models import build_pins

        args.out.write_text(json.dumps(build_pins(HfApi()), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    elif args.command == "clip-ref":
        from .clip import CLIP

        print(f"{CLIP[0]}@{CLIP[1]}")
    elif args.command == "review-write":
        from .review import dropped_counts, write_ready

        identities, images = dropped_counts(args.report)
        _dump(write_ready(args.out, summary=args.summary, split=args.split, kept=args.kept, raw=args.raw, agreement=args.agreement,
                          train_annotation=args.train_annotation, crops=args.crops, v6_sha=args.v6_sha, dropped_identities=identities, dropped_images=images))
    elif args.command == "review-verify":
        from .review import check_approval

        state, manifest = check_approval(args.ready, args.approved, split=args.split, kept=args.kept, raw=args.raw, agreement=args.agreement,
                                         train_annotation=args.train_annotation, crops=args.crops, require_approval=not args.wait,
                                         expect_crop_manifest=args.expect_crop_manifest)
        if state != "approved":
            return 3
        print(manifest)
        return 0
    elif args.command == "export-split":
        from .annotations import export_split_images, kept_files

        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        payload = json.loads(args.specs.read_text(encoding="utf-8"))
        _dump(export_split_images(manifest, args.split, kept_files(args.gen_dir / "filter.jsonl"), payload["specs"], args.gen_dir / "crops", args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
