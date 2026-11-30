from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import PurePosixPath

import torch
from torch.utils.data import Sampler


def parse_source_ratio(text: str) -> dict[str, Fraction]:
    ratio: dict[str, Fraction] = {}
    for part in text.split(","):
        name, sep, value = part.partition("=")
        name = name.strip()
        if not sep or not name or name in ratio:
            raise ValueError(f"Bad source ratio entry {part!r}; expected NAME=WEIGHT with unique names")
        try:
            weight = Fraction(value.strip())
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError(f"Bad source ratio weight {value!r}") from error
        if weight <= 0:
            raise ValueError(f"Source ratio weight for {name} must be positive")
        ratio[name] = weight
    if not ratio:
        raise ValueError("Source ratio needs at least one source")
    return ratio


def source_of(path: str) -> str:
    parts = PurePosixPath(path).parts
    if len(parts) < 2 or parts[0] in ("/", "..", "."):
        raise ValueError(f"Image path {path!r} has no source directory")
    return parts[0]


def caption_sources(split) -> list[str]:
    return [source_of(split.images[index]) for index in split.caption_images]


def image_sources(split) -> list[str]:
    return [source_of(path) for path in split.images]


def source_weights(sources: list[str], ratio: dict[str, Fraction]) -> tuple[list[float], dict]:
    counts = Counter(sources)
    if set(counts) != set(ratio):
        raise ValueError(f"Training sources {sorted(counts)} do not match the source ratio {sorted(ratio)}")
    total = sum(ratio.values())
    per_sample = {name: ratio[name] / (total * counts[name]) for name in ratio}
    lowest = min(per_sample.values())
    names = sorted(ratio)
    report = {
        "unit": "caption",
        "num_samples": len(sources),
        "replacement": True,
        "ratio": {name: str(ratio[name]) for name in names},
        "counts": {name: counts[name] for name in names},
        "natural_share": {name: str(Fraction(counts[name], len(sources))) for name in names},
        "target_share": {name: str(ratio[name] / total) for name in names},
        "per_sample_weight": {name: str(per_sample[name]) for name in names},
        "per_sample_weight_float": {name: float(per_sample[name]) for name in names},
        "relative_weight": {name: str(per_sample[name] / lowest) for name in names},
    }
    return [float(per_sample[name]) for name in sources], report


class SourceRatioSampler(Sampler):
    def __init__(self, weights, num_samples: int, seed: int):
        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples, self.seed, self.epoch = num_samples, seed, 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch)
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True, generator=generator).tolist())
