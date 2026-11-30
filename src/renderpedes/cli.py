"""Command line: prepare -> pilot -> caption -> build."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import itertools
import json
import random
import statistics
import sys
import time
from pathlib import Path

from .build import build
from .captioner import PERSONAS, PROMPT_VERSION, CaptionError, Captioner, DEFAULT_MODEL
from .dataset import DEFAULT_CORPUS, sample_crops, scan_corpus
from .store import CaptionedCrop, CaptionStore

DEFAULT_OUT = Path("out")


def _sampled(corpus: Path, seed: int):
    return sample_crops(scan_corpus(corpus), seed=seed, corpus=corpus)


def cmd_prepare(args) -> int:
    """Scan the corpus, sample four crops per identity, report the shape."""
    crops = _sampled(args.corpus, args.seed)
    by_split = {s: [c for c in crops if c.split == s] for s in ("train", "val", "test")}
    print(f"corpus       {args.corpus}")
    print(f"sampled      {len(crops)} crops / {len({c.identity for c in crops})} identities")
    for split, items in by_split.items():
        print(f"  {split:<10} {len(items):>6} crops  {len({c.identity for c in items}):>5} identities")
    manifest = args.out / "sampled_crops.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps([c.file_path for c in crops], indent=1))
    print(f"manifest     {manifest}")
    return 0


def _caption_one(captioner: Captioner, crop, corpus: Path, store: CaptionStore) -> bool:
    try:
        captions = captioner.caption_pair(corpus / crop.file_path)
    except CaptionError as error:
        store.fail(crop, str(error))
        return False
    store.append(
        CaptionedCrop.build(
            crop, captions,
            model=captioner.model, prompt_version=PROMPT_VERSION,
            upscale=captioner.upscale, think=captioner.think,
        )
    )
    return True


def cmd_caption(args) -> int:
    """Caption sampled crops, skipping whatever an earlier run already finished."""
    crops = _sampled(args.corpus, args.seed)
    if args.identities:
        keep = sorted({c.identity for c in crops})[: args.identities]
        crops = [c for c in crops if c.identity in set(keep)]

    store = CaptionStore(args.store)
    done = store.done()
    todo = [c for c in crops if c.file_path not in done]
    print(f"{len(crops)} sampled, {len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return 0

    captioner = Captioner(
        model=args.model, upscale=args.upscale, think=args.think,
        timeout=args.timeout, attempts=args.attempts,
    )
    started, ok, failed = time.time(), 0, 0
    with futures.ThreadPoolExecutor(args.concurrency) as pool:
        pending = [pool.submit(_caption_one, captioner, c, args.corpus, store) for c in todo]
        for index, future in enumerate(futures.as_completed(pending), 1):
            if future.result():
                ok += 1
            else:
                failed += 1
            if index % 25 == 0 or index == len(todo):
                rate = index / (time.time() - started)
                remaining = (len(todo) - index) / rate / 3600
                print(
                    f"  {index}/{len(todo)}  ok={ok} failed={failed}  "
                    f"{rate:.2f} crops/s  ~{remaining:.1f}h left",
                    flush=True,
                )
    print(f"done: {ok} captioned, {failed} failed (see {store.failures_path})")
    return 0


def cmd_pilot(args) -> int:
    """The 2x2 grid: upscale on/off crossed with thinking on/off, on fixed crops.

    Reports the three agreed measures -- length in range, persona vocabulary overlap,
    and throughput -- plus the captions themselves, since hallucination is judged by
    eye against the images.
    """
    crops = _sampled(args.corpus, args.seed)
    rng = random.Random(args.seed)
    sample = rng.sample(crops, args.images)
    results = {}

    for upscale, think in itertools.product(args.upscales, args.thinks):
        label = f"upscale={upscale} think={think}"
        captioner = Captioner(model=args.model, upscale=upscale, think=think, timeout=args.timeout)
        started = time.time()
        pairs = []
        with futures.ThreadPoolExecutor(args.concurrency) as pool:
            for crop, result in zip(
                sample,
                pool.map(lambda c: _try_pair(captioner, args.corpus / c.file_path), sample),
            ):
                if result is not None:
                    pairs.append((crop, result))
        elapsed = time.time() - started

        lengths = [len(c.text.split()) for _, pair in pairs for c in pair]
        overlaps = [_jaccard(pair[0].text, pair[1].text) for _, pair in pairs]
        results[label] = {
            "captioned": f"{len(pairs)}/{len(sample)}",
            "words_mean": round(statistics.mean(lengths), 1) if lengths else 0,
            "in_20_30_words": f"{sum(1 for n in lengths if 20 <= n <= 30) / len(lengths):.0%}" if lengths else "-",
            "persona_overlap": round(statistics.mean(overlaps), 3) if overlaps else 0,
            "seconds_per_crop": round(elapsed / max(len(sample), 1), 1),
        }
        print(f"\n=== {label} ===", flush=True)
        print(json.dumps(results[label], indent=2), flush=True)
        for crop, pair in pairs[: args.show]:
            print(f"  {crop.file_path}")
            for caption in pair:
                print(f"    [{caption.persona}] {caption.text}")

    print("\n=== summary ===")
    print(json.dumps(results, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot.json").write_text(
        json.dumps({"images": [c.file_path for c in sample], "results": results}, indent=2)
    )
    return 0


def _try_pair(captioner: Captioner, path: Path):
    try:
        return captioner.caption_pair(path)
    except CaptionError as error:
        print(f"  ! {error}", file=sys.stderr)
        return None


def _jaccard(left: str, right: str) -> float:
    a = {w.strip(".,").lower() for w in left.split()}
    b = {w.strip(".,").lower() for w in right.split()}
    return len(a & b) / len(a | b) if a | b else 0.0


def cmd_bench(args) -> int:
    """Measure crops per second at each concurrency, to pick one for the long run."""
    crops = _sampled(args.corpus, args.seed)
    sample = random.Random(args.seed).sample(crops, args.images)
    captioner = Captioner(model=args.model, upscale=args.upscale, think=args.think, timeout=args.timeout)
    for concurrency in args.concurrencies:
        started = time.time()
        with futures.ThreadPoolExecutor(concurrency) as pool:
            list(pool.map(lambda c: _try_pair(captioner, args.corpus / c.file_path), sample))
        elapsed = time.time() - started
        per_crop = elapsed / len(sample)
        print(
            f"concurrency={concurrency:<3} {per_crop:.2f}s/crop  "
            f"full run of 32000 = {32000 * per_crop / 3600:.1f}h",
            flush=True,
        )
    return 0


def cmd_build(args) -> int:
    counts = build(CaptionStore(args.store), args.out)
    print(json.dumps(counts, indent=2))
    print(f"wrote {args.out / 'randperson_reid_raw.json'} and {args.out / 'randperson_meta.jsonl'}")
    return 0


def _train_config(args):
    from .train.data import resolve_dataset
    from .train.engine import Config

    annotations, image_root, image_key = resolve_dataset(args.dataset, args.data_root, args.annotations, args.image_root)
    return Config(
        annotations=annotations, image_root=image_root,
        run_dir=getattr(args, "run_dir", None) or Path("runs") / args.name,
        dataset=args.dataset, data_root=args.data_root, image_key=image_key, limit=getattr(args, "limit", None),
        model=args.clip_model, pretrained=args.pretrained, height=args.height, width=args.width,
        batch_size=args.batch_size, eval_batch_size=args.eval_batch_size, epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, warmup_epochs=args.warmup_epochs, workers=args.workers,
        multi_positive=not args.no_multi_positive, amp=not args.no_amp, device=args.device,
        seed=args.seed, max_steps=args.max_steps,
        early_stop_patience=args.early_stop_patience, early_stop_metric=args.early_stop_metric,
        augmentation=args.augmentation, init_checkpoint=getattr(args, "init_checkpoint", None),
        resume=getattr(args, "resume", None),
        train_persona=getattr(args, "train_persona", "both"),
        train_id_fraction=getattr(args, "train_id_fraction", 1.0),
        train_id_seed=getattr(args, "train_id_seed", 0),
        lora_rank=getattr(args, "lora_rank", 0),
        lora_alpha=getattr(args, "lora_alpha", 32.0),
        label_smoothing=getattr(args, "label_smoothing", 0.0),
        input_mode=getattr(args, "input_mode", "squash"),
        force_quick_gelu=getattr(args, "force_quick_gelu", None),
        train_source_ratio=getattr(args, "train_source_ratio", None),
        train_num_samples=getattr(args, "train_num_samples", None),
        sdm_weight=getattr(args, "sdm_weight", 0.0),
    )


def cmd_finetune(args) -> int:
    from .gen.guard import approval_exit_code
    from .train.engine import finetune

    config = _train_config(args)
    refused = approval_exit_code(config.annotations, config.image_root)
    if refused is not None:
        return refused
    if config.resume == Path("last.pt"):
        config.resume = config.run_dir / "last.pt"
    finetune(config, cli_args=vars(args), no_wandb=args.no_wandb, diag=getattr(args, "diag_transfer", False))
    return 0


def cmd_evaluate(args) -> int:
    from .train.engine import evaluate_checkpoint

    config = _train_config(args)
    metrics = evaluate_checkpoint(config, args.checkpoint, args.split, cli_args=vars(args), no_wandb=args.no_wandb)
    print(json.dumps(metrics, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2))
    return 0


def cmd_extract_clip(args) -> int:
    from .train.extract_clip import command

    return command(args)


def _clip_arguments(parser) -> None:
    from .gen.clip import PINNED_REF

    parser.add_argument("--dataset", choices=("custom", "cuhk-pedes", "icfg-pedes", "rstpreid"), default="custom")
    parser.add_argument("--data-root", type=Path, default=Path("datasets/benchmarks"))
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_OUT / "randperson_reid_raw.json")
    parser.add_argument("--image-root", type=Path, default=Path("datasets/RandPerson/imgs"))
    parser.add_argument("--name", default="clip-vitb16")
    parser.add_argument("--clip-model", default="ViT-B-16")
    parser.add_argument("--pretrained", default=PINNED_REF)
    parser.add_argument("--force-quick-gelu", action="store_true", default=None)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--early-stop-metric", default="R@1")
    parser.add_argument("--augmentation", choices=("basic", "erase", "color_erase"), default="basic")
    parser.add_argument("--input-mode", choices=("squash", "letterbox"), default="squash")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.2)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-multi-positive", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", default="cuda")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="renderpedes", description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--store", type=Path, default=DEFAULT_OUT / "captions.jsonl")
    parser.add_argument("--timeout", type=float, default=120.0)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="scan and sample; write the crop manifest").set_defaults(func=cmd_prepare)

    caption = sub.add_parser("caption", help="generate caption pairs (resumable)")
    caption.add_argument("--concurrency", type=int, default=4,
                     help="beyond 4 Ollama serialises on one model instance; measured flat")
    caption.add_argument("--upscale", type=int, default=4)
    caption.add_argument("--think", action="store_true")
    caption.add_argument("--attempts", type=int, default=3)
    caption.add_argument("--identities", type=int, help="limit to the first N identities")
    caption.set_defaults(func=cmd_caption)

    pilot = sub.add_parser("pilot", help="2x2 grid over upscale and thinking")
    pilot.add_argument("--images", type=int, default=20)
    pilot.add_argument("--concurrency", type=int, default=4)
    pilot.add_argument("--show", type=int, default=5)
    pilot.add_argument("--upscales", type=int, nargs="+", default=[1, 4])
    pilot.add_argument("--thinks", type=lambda v: v == "true", nargs="+", default=[False, True])
    pilot.set_defaults(func=cmd_pilot)

    bench = sub.add_parser("bench", help="crops per second at several concurrencies")
    bench.add_argument("--images", type=int, default=12)
    bench.add_argument("--upscale", type=int, default=4)
    bench.add_argument("--think", action="store_true")
    bench.add_argument("--concurrencies", type=int, nargs="+", default=[4, 8, 12])
    bench.set_defaults(func=cmd_bench)

    sub.add_parser("build", help="assemble the published dataset").set_defaults(func=cmd_build)

    finetune = sub.add_parser("finetune", help="fine-tune OpenCLIP on the published dataset")
    _clip_arguments(finetune)
    finetune.add_argument("--init-checkpoint", type=Path, help="load model weights only; start a fresh training run")
    finetune.add_argument("--run-dir", type=Path, help="output directory (default: runs/NAME)")
    finetune.add_argument("--resume", type=Path, nargs="?", const=Path("last.pt"))
    finetune.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    finetune.add_argument("--train-persona", choices=("both", "0", "1"), default="both")
    finetune.add_argument("--train-id-fraction", type=float, default=1.0)
    finetune.add_argument("--train-id-seed", type=int, default=0)
    finetune.add_argument("--train-source-ratio", help="sample training captions so each source gets this share, e.g. synth=1,gen=2")
    finetune.add_argument("--train-num-samples", type=int, default=None, help="draws per epoch for --train-source-ratio; default is the number of training captions")
    finetune.add_argument("--lora-rank", type=int, default=0)
    finetune.add_argument("--lora-alpha", type=float, default=32.0)
    finetune.add_argument("--label-smoothing", type=float, default=0.0)
    finetune.add_argument("--sdm-weight", type=float, default=0.0, help="IRRA SDM weight added beside the contrastive loss; 0 leaves that loss unchanged")
    finetune.set_defaults(func=cmd_finetune)

    evaluate = sub.add_parser("evaluate", help="text-to-image retrieval metrics for a checkpoint")
    _clip_arguments(evaluate)
    evaluate.add_argument("--checkpoint", type=Path)
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--split", default="test", choices=("train", "val", "test"))
    evaluate.add_argument("--output", type=Path)
    evaluate.set_defaults(func=cmd_evaluate)

    extract = sub.add_parser("extract-clip", help="extract strictly verified OpenCLIP backbone weights")
    extract.add_argument("source", type=Path)
    extract.add_argument("target", type=Path)
    extract.set_defaults(func=cmd_extract_clip)


    from .train.rde_irra_cli import add_arguments

    for method in ("rde", "irra"):
        add_arguments(sub.add_parser(method, help=f"train {method.upper()} on RenderPEDES"), method)
    add_arguments(sub.add_parser("cmadapter", help="train CM-Adapter with HMER on a frozen CLIP"), "cmadapter")

    args = parser.parse_args(argv)
    return args.func(args)
