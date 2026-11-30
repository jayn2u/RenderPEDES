"""Caption the RandPerson crops and split the annotations by identity."""

from pathlib import Path

from scripts.reproduction import run


def main():
    images = Path("datasets/RandPerson/imgs")
    if not images.is_dir():
        raise SystemExit(f"Download the RandPerson crops and place them in {images}.")
    output = Path("data/randperson")
    output.mkdir(parents=True, exist_ok=True)
    captions = output / "captions.jsonl"
    raw = output / "randperson_reid_raw.json"
    split = output / "split.json"
    cli = ("-m", "renderpedes", "--corpus", images, "--out", output, "--store", captions)
    run(*cli, "prepare")
    run(*cli, "--model", "gemma4:26b", "--seed", "0", "caption", "--concurrency", "8", "--upscale", "4")
    run(*cli, "build")
    run("scripts/make_synth622_split.py", "--write-split", raw, split)
    run("scripts/make_synth622_split.py", "--materialize", raw, split, output / "train.json")


if __name__ == "__main__":
    main()
