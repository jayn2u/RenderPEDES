from __future__ import annotations

import json
import random
from pathlib import Path

SPEC_VERSION = "renderpedes-gen-spec-v1"
DEFAULT_SEED = 20261101
MAX_IMAGES_PER_SPEC = 2

COLORS = ("black", "white", "gray", "red", "blue", "green", "yellow", "orange", "pink", "purple", "brown", "beige")
DARK_COLORS = ("black", "gray", "blue", "brown", "beige", "white")
SHOE_COLORS = ("black", "white", "gray", "brown", "red", "blue")
HAIR_COLORS = ("black", "brown", "blonde", "gray", "red")

ATTRIBUTES = (
    "gender", "age", "build", "hair_length", "hair_color", "top_type", "top_color",
    "bottom_type", "bottom_color", "shoes", "shoe_color", "bag", "accessory",
)

AGE = {"teenage": 0.08, "young adult": 0.42, "middle-aged": 0.35, "elderly": 0.15}
BUILD = {"slim": 0.35, "average": 0.45, "heavyset": 0.2}
HAIR_LENGTH = {
    "man": {"short": 0.72, "medium-length": 0.12, "long": 0.04, "bald": 0.12},
    "woman": {"short": 0.18, "medium-length": 0.32, "long": 0.5, "bald": 0.0},
}
HAIR_COLOR = {"black": 0.45, "brown": 0.3, "blonde": 0.12, "gray": 0.08, "red": 0.05}
TOPS = {
    "man": {"t-shirt": 0.25, "shirt": 0.17, "hoodie": 0.1, "jacket": 0.18, "sweater": 0.1, "coat": 0.1, "polo shirt": 0.06, "tank top": 0.04},
    "woman": {"t-shirt": 0.2, "shirt": 0.1, "blouse": 0.1, "hoodie": 0.07, "jacket": 0.15, "sweater": 0.1, "coat": 0.1, "dress": 0.14, "tank top": 0.04},
}
BOTTOMS = {
    "man": {"jeans": 0.38, "trousers": 0.32, "shorts": 0.17, "sweatpants": 0.13},
    "woman": {"jeans": 0.3, "trousers": 0.2, "shorts": 0.1, "skirt": 0.25, "leggings": 0.15},
}
SHOES = {
    "man": {"sneakers": 0.5, "boots": 0.15, "dress shoes": 0.2, "sandals": 0.15},
    "woman": {"sneakers": 0.4, "boots": 0.17, "flats": 0.13, "heels": 0.18, "sandals": 0.12},
}
BAG = {"none": 0.4, "backpack": 0.25, "shoulder bag": 0.15, "handbag": 0.1, "plastic bag": 0.05, "suitcase": 0.05}
ACCESSORY = {"none": 0.5, "glasses": 0.14, "sunglasses": 0.08, "cap": 0.1, "hat": 0.06, "scarf": 0.06, "umbrella": 0.06}

VIEWS = (
    "seen from the front, walking toward the camera",
    "seen from behind, walking away from the camera",
    "seen from the side, walking left to right",
    "seen from the side, walking right to left",
    "seen at a three-quarter angle from the front",
    "seen at a three-quarter angle from behind",
)
CAMERAS = (
    "a ceiling-mounted CCTV camera",
    "a security camera mounted on a lamp post",
    "a high-angle surveillance camera on a building wall",
    "an elevated street camera about three meters up",
)
SCENES = (
    "a city sidewalk next to shop fronts", "a zebra crosswalk at a road intersection",
    "a shopping mall corridor", "a university campus plaza", "a subway station concourse",
    "an outdoor parking lot", "a paved path in a public park", "a building entrance with glass doors",
    "a train platform", "a busy market street", "an office lobby", "a residential street with parked cars",
    "a bus stop on a wide avenue", "a pedestrian bridge", "an airport terminal hallway", "a supermarket entrance",
)
LIGHTING = (
    "overcast daylight", "bright midday sun with hard shadows", "evening under orange street lights",
    "indoor fluorescent lighting", "late afternoon warm light", "light rain with wet ground",
    "dim early morning light", "night with mixed artificial light",
)


def _pick(rng: random.Random, table: dict[str, float]) -> str:
    keys = [key for key, weight in table.items() if weight > 0]
    return rng.choices(keys, weights=[table[key] for key in keys], k=1)[0]


def sample_spec(rng: random.Random, pid: int) -> dict:
    gender = rng.choice(("man", "woman"))
    age = _pick(rng, AGE)
    hair_length = _pick(rng, HAIR_LENGTH[gender])
    if age == "elderly" and hair_length != "bald":
        hair_color = rng.choice(("gray", "gray", "gray", "black", "brown"))
    else:
        hair_color = _pick(rng, HAIR_COLOR)
    top_type = _pick(rng, TOPS[gender])
    top_color = rng.choice(COLORS)
    if top_type == "dress":
        bottom_type, bottom_color = "none", "none"
    else:
        bottom_type = _pick(rng, BOTTOMS[gender])
        bottom_color = rng.choice(DARK_COLORS if rng.random() < 0.7 else COLORS)
        while bottom_color == top_color and rng.random() < 0.7:
            bottom_color = rng.choice(COLORS)
    return {
        "id": pid,
        "gender": gender,
        "age": age,
        "build": _pick(rng, BUILD),
        "hair_length": hair_length,
        "hair_color": "none" if hair_length == "bald" else hair_color,
        "top_type": top_type,
        "top_color": top_color,
        "bottom_type": bottom_type,
        "bottom_color": bottom_color,
        "shoes": _pick(rng, SHOES[gender]),
        "shoe_color": rng.choice(SHOE_COLORS),
        "bag": _pick(rng, BAG),
        "accessory": _pick(rng, ACCESSORY),
    }


def sample_specs(count: int, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)
    return [sample_spec(rng, pid) for pid in range(count)]


def _article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def _person_noun(spec: dict) -> str:
    if spec["age"] == "teenage":
        return "teenage boy" if spec["gender"] == "man" else "teenage girl"
    return f"{spec['age']} {spec['gender']}"


def _hair(spec: dict) -> str:
    if spec["hair_length"] == "bald":
        return "a bald head"
    return f"{spec['hair_length']} {spec['hair_color']} hair"


def _bag(spec: dict) -> str:
    bag = spec["bag"]
    if bag == "none":
        return "carrying no bag"
    if bag == "backpack":
        return "wearing a backpack"
    if bag == "suitcase":
        return "pulling a rolling suitcase"
    if bag == "plastic bag":
        return "carrying a plastic shopping bag in one hand"
    return f"carrying a {bag}"


def _accessory(spec: dict) -> str:
    accessory = spec["accessory"]
    if accessory == "none":
        return ""
    if accessory == "umbrella":
        return ", holding a closed umbrella"
    return f", wearing {accessory}" if accessory.endswith("es") else f", wearing a {accessory}"


def _outfit(spec: dict) -> str:
    top = f"{_article(spec['top_color'])} {spec['top_color']} {spec['top_type']}"
    shoes = f"{spec['shoe_color']} {spec['shoes']}"
    if spec["bottom_type"] == "none":
        return f"wearing {top} and {shoes}"
    bottom = spec["bottom_type"]
    article = _article(spec["bottom_color"]) + " " if bottom == "skirt" else ""
    return f"wearing {top}, {article}{spec['bottom_color']} {bottom} and {shoes}"


def view_plan(spec: dict, image_index: int, seed: int = DEFAULT_SEED) -> dict:
    rng = random.Random(f"{seed}:{spec['id']}")
    views = rng.sample(range(len(VIEWS)), 2)
    scenes = rng.sample(range(len(SCENES)), 2)
    lights = rng.sample(range(len(LIGHTING)), 2)
    cameras = [rng.randrange(len(CAMERAS)) for _ in range(2)]
    return {
        "view": VIEWS[views[image_index]],
        "scene": SCENES[scenes[image_index]],
        "lighting": LIGHTING[lights[image_index]],
        "camera": CAMERAS[cameras[image_index]],
        "seed": rng.randrange(2**31) if image_index == 0 else (rng.randrange(2**31) + 7919) % 2**31,
    }


def spec_prompt(spec: dict, plan: dict) -> str:
    return (
        f"Realistic security camera footage from {plan['camera']}, high-angle view looking down at {plan['scene']}, {plan['lighting']}. "
        f"A single pedestrian in the middle of the frame, full body visible from head to feet: {_article(spec['build'])} {spec['build']} {_person_noun(spec)} with {_hair(spec)}, "
        f"{_outfit(spec)}, {_bag(spec)}{_accessory(spec)}. The person is {plan['view']}. "
        "Nobody else nearby. Natural candid photo, ordinary people, slight CCTV grain, no text, no watermark."
    )


def image_name(pid: int, image_index: int) -> str:
    return f"{pid:06d}_v{image_index}.jpg"


def check_images_per_spec(images_per_spec: int) -> int:
    if isinstance(images_per_spec, bool) or not isinstance(images_per_spec, int) or not 1 <= images_per_spec <= MAX_IMAGES_PER_SPEC:
        raise ValueError(f"images_per_spec must be an integer in 1..{MAX_IMAGES_PER_SPEC}, got {images_per_spec!r}")
    return images_per_spec


def build_jobs(specs: list[dict], images_per_spec: int = 2, seed: int = DEFAULT_SEED) -> list[dict]:
    check_images_per_spec(images_per_spec)
    jobs = []
    for spec in specs:
        for index in range(images_per_spec):
            plan = view_plan(spec, index, seed)
            jobs.append({"id": spec["id"], "image_index": index, "file": image_name(spec["id"], index), "prompt": spec_prompt(spec, plan), **plan})
    return jobs


def write_specs(path: Path, count: int, seed: int = DEFAULT_SEED, images_per_spec: int = 2) -> dict:
    check_images_per_spec(images_per_spec)
    path = Path(path)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        requested = {"version": SPEC_VERSION, "count": count, "seed": seed, "images_per_spec": images_per_spec}
        found = {key: existing.get(key) for key in requested}
        if found != requested:
            raise ValueError(f"Existing spec file {path} does not match the request: found {found}, requested {requested}")
    specs = sample_specs(count, seed)
    payload = {"version": SPEC_VERSION, "seed": seed, "count": count, "images_per_spec": images_per_spec, "specs": specs, "jobs": build_jobs(specs, images_per_spec, seed)}
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError(f"Refusing to overwrite differing spec file: {path}")
    path.write_text(content, encoding="utf-8")
    return payload


def total_images(path: Path) -> int:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    per_spec = check_images_per_spec(payload["images_per_spec"])
    total = len(payload["specs"]) * per_spec
    if len(payload["jobs"]) != total or payload["count"] != len(payload["specs"]):
        raise ValueError(f"Spec file {path} is inconsistent: {len(payload['specs'])} specs x {per_spec} != {len(payload['jobs'])} jobs")
    return total
