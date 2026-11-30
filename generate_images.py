"""Generate, filter, caption, and split the diffusion dataset."""

from pathlib import Path

from scripts.make_p6_mix import digest
from scripts.reproduction import run


def main():
    output = Path("data/generated")
    output.mkdir(parents=True, exist_ok=True)
    specs = output / "specs.json"
    stats = output / "filter-stats.json"
    kept = output / "kept.json"
    captions = output / "caption"
    raw = output / "annotated.json"
    agreement = output / "agreement.json"
    split = output / "split.json"
    annotations = output / "train.json"
    report = output / "split-report.json"
    cli = ("-m", "renderpedes.gen")
    run(*cli, "specs", "--count", "10000", "--images-per-spec", "2", "--out", specs)
    run(*cli, "generate", "--specs", specs, "--generator", "z-image-turbo", "--out", output)
    run(*cli, "filter", "--specs", specs, "--out", output, "--stats", stats)
    run(*cli, "kept", "--gen-dir", output, "--out", kept)
    run(*cli, "caption", "--gen-dir", output, "--out", captions, "--prompt-spec", "V6")
    run(*cli, "annotate", "--specs", specs, "--gen-dir", output, "--captions", captions,
        "--out", raw, "--agreement", agreement)
    run("scripts/make_gen622_split.py", "--write-split", kept, split)
    with report.open("w", encoding="utf-8") as stream:
        run("scripts/make_gen622_split.py", "--apply", split, raw, annotations, kept, stdout=stream)
    run(*cli, "review-write", "--out", output / "READY_FOR_REVIEW", "--summary", stats,
        "--split", split, "--kept", kept, "--raw", raw, "--agreement", agreement,
        "--train-annotation", annotations, "--crops", output / "crops", "--report", report,
        "--v6-sha", digest("src/renderpedes/caption_prompts.py"))


if __name__ == "__main__":
    main()
