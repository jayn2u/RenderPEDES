"""Combine the two synthetic datasets and diversify training captions."""

from pathlib import Path

from scripts.make_p6_mix import digest
from scripts.reproduction import run


def main():
    randperson = Path("data/randperson")
    generated = Path("data/generated")
    mixed = Path("data/mixed")
    images = Path("datasets/RandPerson/imgs").resolve()
    randperson_annotations = randperson / "train.json"
    randperson_split = randperson / "split.json"
    generated_annotations = generated / "train.json"
    generated_split = generated / "split.json"
    randperson_attributes = Path("data/randperson-attributes")
    generated_attributes = generated / "caption" / "attributes.jsonl"
    required = (randperson_annotations, randperson_split, generated_annotations,
                generated_split, generated_attributes)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("Run caption_randperson.py and generate_images.py to prepare " + ", ".join(missing))
    run(
        "scripts/make_p6_mix.py",
        "--synth", randperson_annotations, "--synth-sha256", digest(randperson_annotations),
        "--synth-split", randperson_split, "--synth-split-sha256", digest(randperson_split),
        "--synth-images", images,
        "--gen", generated_annotations, "--gen-sha256", digest(generated_annotations),
        "--gen-split", generated_split, "--gen-split-sha256", digest(generated_split),
        "--gen-images", (generated / "crops").resolve(), "--out", mixed,
    )
    run("scripts/diversify.py", "extract", "--annotations", randperson_annotations,
        "--images", images, "--out", randperson_attributes)
    run("scripts/diversify.py", "apply", "--annotations", mixed / "p6_mix_622.json",
        "--randperson-attributes", randperson_attributes / "attributes.jsonl",
        "--generated-attributes", generated_attributes, "--out", mixed / "diverse.json")


if __name__ == "__main__":
    main()
