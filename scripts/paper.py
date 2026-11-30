"""Run and summarize the paper's synthetic-only training recipes."""
import argparse
import json
from math import isfinite
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import sys


CONFIG = Path(__file__).resolve().parents[1] / "configs/paper.json"
PAPER = json.loads(CONFIG.read_text())
BENCHMARKS = PAPER["benchmarks"]


def commands(recipe, args, seed):
    method = recipe.get("method", "finetune")
    run = args.runs / args.table / args.row / str(seed)
    cli = [sys.executable, "-m", "renderpedes"]
    common = [
        "--annotations", str(args.annotations), "--image-root", str(args.images),
        "--device", args.device, "--no-wandb", "--data-root", str(args.benchmarks),
        "--batch-size", "64", "--eval-batch-size", "128", "--workers", str(args.workers),
    ]
    train = [
        *cli, method, *common, "--run-dir", str(run), "--seed", str(seed),
        "--epochs", "30", "--early-stop-patience", "5", "--warmup-epochs", "1",
        "--lr", "1e-4" if method == "cmadapter" else "1e-5",
    ]
    if "source_ratio" in recipe:
        train.extend(("--train-source-ratio", recipe["source_ratio"]))
    if "draws" in recipe:
        train.extend(("--train-num-samples", str(recipe["draws"])))
    if method != "finetune":
        train.extend(("--val-datasets", "synthetic", "--select-on", "synthetic",
                      "--time-target-dataset", "synthetic", "--test-datasets", *BENCHMARKS))
        if recipe["data"] == "diverse":
            train.extend(("--image-augmentation", "basic"))
            if method in ("irra", "rde"):
                train.append("--grad-checkpointing")
        return [train]
    train.extend(("--dataset", "custom", "--force-quick-gelu", "--augmentation", "basic",
                  "--early-stop-metric", "R@1", "--weight-decay", "0.2"))
    evaluate = [
        [*cli, "evaluate", *common, "--dataset", benchmark, "--force-quick-gelu",
         "--split", "test", "--checkpoint", str(run / "best.pt"),
         "--output", str(run / f"eval_{benchmark}.json")]
        for benchmark in BENCHMARKS
    ]
    return [train, *evaluate]


def summarize(table, root):
    print("| Condition | " + " | ".join(BENCHMARKS) + " |")
    print("| --- | ---: | ---: | ---: |")
    for name, recipe in PAPER[table].items():
        group, row = recipe.get("reuse", f"{table}/{name}").split("/")
        values = []
        for benchmark in BENCHMARKS:
            scores = []
            for seed in PAPER[group][row]["seeds"]:
                data = json.loads((root / group / row / str(seed) / f"eval_{benchmark}.json").read_text())
                if data["dataset"] != benchmark or data["split"] != "test":
                    raise ValueError(f"{group}/{row}/{seed} is not the official {benchmark} test")
                score = data["R@1"]
                if not isfinite(score) or not 0 <= score <= 100:
                    raise ValueError(f"Invalid Recall@1 for {name}")
                scores.append(score)
            values.append(f"{mean(scores):.2f}")
        print(f"| {name} | " + " | ".join(values) + " |")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run")
    summary = modes.add_parser("summarize")
    for mode in (run, summary):
        mode.add_argument("table", choices=("table2", "table3"))
        mode.add_argument("--runs", type=Path, default=Path("runs/paper"))
    run.add_argument("row")
    for name in ("annotations", "images", "benchmarks"):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--seed", type=int)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--device", default="cuda")
    run.add_argument("--print", action="store_true", help="Print commands without running them")
    args = parser.parse_args(argv)
    if args.mode == "summarize":
        summarize(args.table, args.runs)
        return
    recipe = PAPER[args.table].get(args.row)
    if recipe is None:
        parser.error(f"Unknown row {args.row!r} for {args.table}")
    if "reuse" in recipe:
        parser.error(f"Run {recipe['reuse']} for this row")
    seeds = recipe["seeds"] if args.seed is None else [args.seed]
    if not set(seeds).issubset(recipe["seeds"]):
        parser.error(f"Supported seeds are {recipe['seeds']}")
    if not args.print:
        from renderpedes.train.data import assert_synthetic_location

        assert_synthetic_location(args.annotations, args.images)
    for seed in seeds:
        for command in commands(recipe, args, seed):
            print(shlex.join(command), flush=True)
            if not args.print:
                subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
