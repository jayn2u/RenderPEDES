"""Train and evaluate the paper's contrastive learning recipes."""

import argparse
from pathlib import Path

from scripts import paper


DATA_INPUTS = {
    "randperson": ("data/randperson/train.json", "datasets/RandPerson/imgs"),
    "generated": ("data/generated/train.json", "data/generated/crops"),
    "mixed": ("data/mixed/p6_mix_622.json", "data/mixed/images"),
    "diverse": ("data/mixed/diverse.json", "data/mixed/images"),
}
BENCHMARKS = Path("datasets/benchmarks")
BENCHMARK_INPUTS = (
    "CUHK-PEDES/reid_raw.json",
    "ICFG-PEDES/ICFG-PEDES.json",
    "RSTPReid/data_captions.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", nargs="?", choices=("table2", "table3"), default="table2")
    parser.add_argument("row", nargs="?", default="mixed-diverse")
    parser.add_argument("--print", action="store_true", help="Show commands without running them")
    args = parser.parse_args()
    recipe = paper.PAPER[args.table].get(args.row)
    if recipe is None:
        parser.error(f"Unknown row for {args.table}. See configs/paper.json.")
    if "reuse" in recipe:
        parser.error(f"Use the results from {recipe['reuse']} for this row.")
    annotations, images = DATA_INPUTS[recipe["data"]]
    command = [
        "run", args.table, args.row, "--annotations", annotations,
        "--images", images, "--benchmarks", str(BENCHMARKS),
    ]
    if args.print:
        command.append("--print")
    else:
        files = [Path(annotations), *(BENCHMARKS / path for path in BENCHMARK_INPUTS)]
        missing = [str(path) for path in files if not path.is_file()]
        folders = [Path(images), *(BENCHMARKS / Path(path).parent / "imgs" for path in BENCHMARK_INPUTS)]
        missing.extend(str(path) for path in folders if not path.is_dir())
        if missing:
            parser.error("Missing inputs. Follow the README to prepare " + ", ".join(missing))
    paper.main(command)


if __name__ == "__main__":
    main()
