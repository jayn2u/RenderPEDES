"""The RandPerson image corpus: parsing filenames, sampling crops, assigning splits.

Nothing here touches a model. Everything is deterministic given the corpus and a
seed, so the sampling and the split can be verified without inference.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "datasets" / "RandPerson" / "imgs"

# 000000_s00_c00_f000228.jpg
_CROP_NAME = re.compile(r"^(?P<pid>\d{6})_s(?P<scene>\d+)_c(?P<camera>\d+)_f(?P<frame>\d+)\.jpg$")

CROPS_PER_IDENTITY = 4
VAL_IDENTITIES = 1000
TEST_IDENTITIES = 1000


@dataclass(frozen=True, slots=True)
class Crop:
    """One pedestrian cut out of a rendered frame."""

    identity: int
    scene: int
    camera: int
    frame: int
    file_path: str  # relative to the corpus root, e.g. "randperson_subset/000000_....jpg"

    @property
    def split(self) -> str:
        return split_of(self.identity)


def parse_crop(file_path: str) -> Crop | None:
    """Parse a corpus-relative path. Returns None for anything that is not a crop."""
    match = _CROP_NAME.match(Path(file_path).name)
    if match is None:
        return None
    return Crop(
        identity=int(match["pid"]),
        scene=int(match["scene"]),
        camera=int(match["camera"]),
        frame=int(match["frame"]),
        file_path=file_path,
    )


def split_of(identity: int) -> str:
    """Splits are identity-disjoint and cut by contiguous identity number.

    Following CUHK-PEDES's absolute sizes rather than its ratios: the last 1,000
    identities are test, the 1,000 before them val, everything below is train. The
    rule is a pure function of the identity, so no manifest is needed to recover it.
    """
    total = 8000
    if identity >= total - TEST_IDENTITIES:
        return "test"
    if identity >= total - TEST_IDENTITIES - VAL_IDENTITIES:
        return "val"
    return "train"


def scan_corpus(corpus: Path = DEFAULT_CORPUS) -> list[Crop]:
    """Every crop in the corpus, in a stable order."""
    crops = []
    for path in sorted(corpus.rglob("*.jpg")):
        crop = parse_crop(str(path.relative_to(corpus)))
        if crop is not None:
            crops.append(crop)
    return crops


def crop_height(crop: Crop, corpus: Path) -> int:
    """Pixel height of a crop, read from the JPEG header rather than decoded."""
    with Image.open(corpus / crop.file_path) as image:
        return image.height


def sample_crops(
    crops: list[Crop],
    *,
    seed: int = 0,
    per_identity: int = CROPS_PER_IDENTITY,
    corpus: Path | None = None,
) -> list[Crop]:
    """Pick `per_identity` crops per identity, each from a different scene.

    Two axes, decided separately. *Which scenes* is random under the seed: scene moves
    lighting, background and camera angle together, so spreading across scenes buys
    the most intra-identity variation, and every identity covers at least 8 scenes so
    a 4-scene sample never has to fall back.

    *Which crop within a scene* is not random -- it is the tallest available. Roughly
    a tenth of crops are under 100 pixels tall, and at that size the captioner starts
    attributing scene clutter to the person: a bush occluding someone's legs came back
    as "carrying a large, dark, bushy object in their right hand". Taking the tallest
    crop in each chosen scene raises median height about 18% at no cost to scene
    diversity, because the scene has already been chosen by then.

    `corpus` is needed to read heights. Without it the tallest-crop rule cannot be
    applied and selection falls back to the seeded random choice, which keeps the
    function usable in tests that have no images on disk.
    """
    by_identity: dict[int, dict[int, list[Crop]]] = defaultdict(lambda: defaultdict(list))
    for crop in crops:
        by_identity[crop.identity][crop.scene].append(crop)

    sampled = []
    for identity in sorted(by_identity):
        by_scene = by_identity[identity]
        rng = random.Random(f"{seed}:{identity}")  # per-identity stream: stable under corpus growth
        scenes = sorted(by_scene)
        if len(scenes) < per_identity:
            raise ValueError(
                f"identity {identity:06d} spans only {len(scenes)} scenes, need {per_identity}"
            )
        for scene in rng.sample(scenes, per_identity):
            candidates = sorted(by_scene[scene], key=lambda c: c.file_path)
            if corpus is None:
                sampled.append(rng.choice(candidates))
            else:
                # max() keeps the first of a tie, and candidates are path-sorted, so
                # the choice stays deterministic.
                sampled.append(max(candidates, key=lambda c: crop_height(c, corpus)))
    return sorted(sampled, key=lambda c: (c.identity, c.file_path))
