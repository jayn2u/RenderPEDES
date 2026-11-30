import argparse
import hashlib
import json
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

BANK = Path(__file__).with_name("p10a_template_bank.json")
MIN_CAPTIONS = 3
MIN_TEMPLATES = 1
MAX_EXCLUDED_SHARE = 0.02
MIX_OFFSET = 8000
PROXY_GEN_OFFSET = 1_000_000
REAL_MARKERS = ("lab_datasets", "cuhk-pedes", "cuhk_pedes", "icfg-pedes", "icfg_pedes", "rstpreid", "reid_raw.json", "data_captions.json")
ABSENT = {"", "none", "unclear", "n/a", "unknown", "null"}
HAIR_LENGTHS = ("short", "long", "shoulder-length", "medium-length", "chin-length", "cropped", "buzzed", "buzz-cut")
PLURAL_HEADS = ("pants", "jeans", "shorts", "trousers", "leggings", "shoes", "boots", "sneakers", "sandals", "glasses", "sunglasses", "slippers",
                "heels", "loafers", "flats", "flip-flops", "earphones", "headphones", "gloves", "tights", "overalls", "joggers", "sweatpants", "earrings")
PRONOUNS = {"man": ("He", "His"), "woman": ("She", "Her"), "unclear": ("The person", "Their")}
SUBJECTS = {"man": ("A man", "The man", "A male"), "woman": ("A woman", "The woman", "A female"), "unclear": ("A person", "The person", "A pedestrian")}
SLOT = re.compile(r"\{([a-z_A-Z]+)\}")


class Refusal(ValueError):
    pass


def refuse_real(path):
    text = str(path).lower()
    for marker in REAL_MARKERS:
        if marker in text:
            raise Refusal(f"{path} looks like a real benchmark file ({marker}); real sets are test only and never feed the bank or training")
    return path


def absent(value):
    return value is None or (isinstance(value, str) and value.strip().lower() in ABSENT)


def article(phrase):
    words = phrase.split()
    head = words[-1].lower() if words else ""
    if head in PLURAL_HEADS or (head.endswith("s") and not head.endswith("ss")):
        return phrase
    return ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase


COLORS = {"black", "white", "gray", "grey", "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "beige", "navy", "dark", "light", "tan",
          "khaki", "maroon", "cream", "olive", "teal", "silver", "gold", "multicolor", "multicolored", "burgundy", "turquoise", "violet", "denim"}
DETAILS = {"sleeves", "sleeve", "sleeveless", "color", "colour", "fit", "length", "knee-length", "ankle-length", "mid-calf", "full-length", "pattern", "patterned",
           "print", "printed", "wash", "straight", "solid", "striped", "plain", "loose", "tight", "slim", "fitted", "cropped", "high-waisted", "short", "long", "zipped",
           "buttoned", "collared", "hooded", "graphic", "logo", "pleated", "ripped", "distressed", "wide-leg", "skinny", "relaxed", "regular", "casual", "formal"}
GENERIC = {"upper": "top", "lower": None, "shoes": "shoes"}


def color_only(part):
    return all(token in COLORS for token in part.lower().replace("-", " ").split())


def garment(value, slot="upper"):
    if absent(value):
        return None, None
    parts = [part.strip() for part in str(value).split(",") if part.strip() and not absent(part)]
    if not parts:
        return None, None
    colors = [part for part in parts if color_only(part)]
    nouns = [part for part in parts if not color_only(part) and part.lower().split()[-1] not in DETAILS]
    if nouns:
        noun = nouns[0]
    elif GENERIC.get(slot):
        noun = GENERIC[slot]
    else:
        return None, None
    if colors and not any(token in COLORS for token in noun.lower().replace("-", " ").split()):
        noun = f"{colors[0]} {noun}"
    details = [part for part in parts if part not in nouns[:1] and part not in colors[:1]]
    head = article(noun)
    return head, ", ".join([head] + details)


def hair_phrase(value):
    if absent(value):
        return None
    parts = [part.strip() for part in str(value).replace(" and ", ",").split(",") if part.strip() and not absent(part)]
    if not parts:
        return None
    if any("bald" in part.lower() for part in parts):
        return "a bald head"
    lengths = [part for part in parts if part.lower() in HAIR_LENGTHS]
    rest = [part for part in parts if part.lower() not in HAIR_LENGTHS]
    text = " ".join(lengths + rest)
    return text if text.lower().endswith("hair") else f"{text} hair"


def items_phrase(values):
    items = [article(str(item).strip()) for item in (values or []) if not absent(item)]
    if not items:
        return None
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


POSES = {"front": "toward the camera", "back": "away from the camera", "left": "to the left", "right": "to the right"}
VIEWS = {"front": "from the front", "back": "from behind", "left": "from the left side", "right": "from the right side"}


def slot_values(attributes, gender):
    gender = gender if gender in PRONOUNS else "unclear"
    upper, upper_long = garment(attributes.get("upper"), "upper")
    lower, lower_long = garment(attributes.get("lower"), "lower")
    shoes, _ = garment(attributes.get("shoes"), "shoes")
    if lower and upper and lower.split()[-1] == upper.split()[-1]:
        lower, lower_long = None, None
    orientation = attributes.get("orientation")
    return {"P": PRONOUNS[gender][0], "upper": upper, "upper_long": upper_long, "lower": lower, "lower_long": lower_long, "shoes": shoes,
            "hair": hair_phrase(attributes.get("hair")), "carried": items_phrase(attributes.get("carried")), "acc": items_phrase(attributes.get("accessories")),
            "pose": POSES.get(str(orientation).lower()) if not absent(orientation) else None,
            "view": VIEWS.get(str(orientation).lower()) if not absent(orientation) else None}


def render(pattern, values, subject):
    sentences = []
    for index, sentence in enumerate(pattern["sentences"]):
        names = SLOT.findall(sentence)
        filled = {name: (subject if name == "S" else values.get(name)) for name in names}
        if any(value is None for value in filled.values()):
            if index == 0:
                return None
            continue
        text = SLOT.sub(lambda match: filled[match.group(1)], sentence)
        sentences.append(text[0].upper() + text[1:])
    if len(sentences) < 2:
        return None
    return " ".join(sentences)


def words(text):
    return len(text.split())


def stable(*parts):
    return int.from_bytes(hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()[:8], "big")


def target_length(bank, key, slot):
    rng = random.Random(stable(bank["seed"], key, slot, "length"))
    bands = bank["length"]["bands"]
    low, high, _ = rng.choices(bands, weights=[band[2] for band in bands])[0]
    return rng.randint(low, high)


def template_captions(bank, key, attributes, gender, count):
    values = slot_values(attributes, gender)
    if values["upper"] is None:
        return []
    limits = bank["length"]
    out, used = [], set()
    for slot in range(count):
        subject = random.Random(stable(bank["seed"], key, slot, "subject")).choice(SUBJECTS[gender if gender in SUBJECTS else "unclear"])
        target = target_length(bank, key, slot)
        options = []
        for pattern in bank["patterns"]:
            if pattern["id"] in used:
                continue
            text = render(pattern, values, subject)
            if text is None or not limits["min_words"] <= words(text) <= limits["max_words"]:
                continue
            options.append((abs(words(text) - target), stable(bank["seed"], key, slot, pattern["id"]), pattern["id"], text))
        if not options:
            break
        _, _, pid, text = min(options)
        used.add(pid)
        out.append({"pattern": pid, "text": text, "target": target})
    return out


def check_bank(bank):
    stats = bank["public_statistics"]["cuhk_pedes"]
    limits = bank["length"]
    problems = []
    if not stats["url"].startswith("https://arxiv.org/"):
        problems.append("CUHK-PEDES statistics must come from the public paper")
    for name, entry in bank["public_statistics"].items():
        refuse_real(entry["url"].replace("https://arxiv.org/abs/", ""))
    if limits["min_words"] != stats["min_words_instruction"] or limits["max_words"] != stats["max_words"] or limits["target_mean"] != stats["mean_words"]:
        problems.append("length limits must equal the published CUHK-PEDES statistics")
    bands = limits["bands"]
    if abs(sum(band[2] for band in bands) - 1.0) > 1e-9 or bands[0][0] != limits["min_words"]:
        problems.append("length bands must sum to 1 and start at the minimum")
    expected = sum(band[2] * (band[0] + band[1]) / 2 for band in bands)
    if abs(expected - limits["target_mean"]) > limits["mean_tolerance"]:
        problems.append(f"band mean {expected:.2f} is not within {limits['mean_tolerance']} of {limits['target_mean']}")
    ids = [pattern["id"] for pattern in bank["patterns"]]
    if len(ids) != len(set(ids)) or len(ids) < 2 * MIN_CAPTIONS:
        problems.append("pattern ids must be unique and at least six")
    known = {"S", "P", "upper", "upper_long", "lower", "lower_long", "shoes", "hair", "carried", "acc", "pose", "view"}
    for pattern in bank["patterns"]:
        if "{S}" not in pattern["sentences"][0] or any(name not in known for sentence in pattern["sentences"] for name in SLOT.findall(sentence)):
            problems.append(f"pattern {pattern['id']} must open with the subject and use known slots only")
    if problems:
        raise Refusal("; ".join(problems))
    return {"version": bank["version"], "patterns": len(ids), "band_mean": round(expected, 3)}


def length_report(texts, bank):
    limits = bank["length"]
    counts = [words(text) for text in texts]
    low, high = bank["public_statistics"]["cuhk_pedes"]["typical_words"]
    report = {"captions": len(counts), "mean_words": statistics.mean(counts) if counts else None, "min_words": min(counts, default=None),
              "max_words": max(counts, default=None), "share_typical": sum(low <= c <= high for c in counts) / len(counts) if counts else None}
    report["pass"] = bool(counts) and abs(report["mean_words"] - limits["target_mean"]) <= limits["mean_tolerance"] and report["min_words"] >= limits["min_words"] \
        and report["max_words"] <= limits["max_words"] and report["share_typical"] >= limits["min_share_typical"]
    return report


def load_attributes(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["file"]] = row.get("attributes")
    return rows


def attribute_key(file_path):
    parts = PurePosixPath(file_path).parts
    if parts[0] == "synth":
        return "synth", str(PurePosixPath(*parts[1:]))
    if parts[0] == "gen" and len(parts) > 2 and parts[1] == "p9b":
        return "gen9b", str(PurePosixPath(*parts[2:]))
    if parts[0] == "gen":
        return "gen622", str(PurePosixPath(*parts[1:]))
    raise Refusal(f"unknown source for {file_path}")


def vote_gender(attribute_rows):
    clear = [row["gender"] for row in attribute_rows if row and row.get("gender") in ("man", "woman")]
    counts = Counter(clear).most_common()
    if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]) or counts[0][1] * 2 <= len(clear):
        return "unclear"
    return counts[0][0]


def ensemble(mix, attributes, bank):
    by_id = defaultdict(list)
    train = [record for record in mix if record["split"] == "train"]
    lookup = {}
    for record in train:
        source, key = attribute_key(record["file_path"])
        if source not in attributes:
            raise Refusal(f"no attribute source {source} for {record['file_path']}")
        lookup[record["file_path"]] = attributes[source].get(key)
        by_id[record["id"]].append(lookup[record["file_path"]])
    genders = {pid: vote_gender(rows) for pid, rows in by_id.items()}
    out, excluded, templates, patterns = [], [], [], Counter()
    for record in train:
        existing = list(record["captions"])
        need = max(MIN_TEMPLATES, MIN_CAPTIONS - len(existing))
        attrs = lookup[record["file_path"]]
        made = template_captions(bank, record["file_path"], attrs, genders[record["id"]], need) if attrs else []
        if len(made) < need:
            excluded.append({"file_path": record["file_path"], "reason": "no attributes" if not attrs else "too few renderable patterns"})
            continue
        templates.extend(item["text"] for item in made)
        patterns.update(item["pattern"] for item in made)
        out.append({**record, "captions": existing + [item["text"] for item in made],
                    "caption_styles": ["existing"] * len(existing) + [f"template:{item['pattern']}" for item in made]})
    return out, excluded, templates, patterns


def main():
    parser = argparse.ArgumentParser(description="Extract attributes and vary training caption styles.")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract")
    extract.add_argument("--annotations", type=Path, required=True)
    extract.add_argument("--images", type=Path, required=True)
    extract.add_argument("--out", type=Path, required=True)
    extract.add_argument("--batch-size", type=int, default=16)
    apply = commands.add_parser("apply")
    apply.add_argument("--annotations", type=Path, required=True)
    apply.add_argument("--randperson-attributes", type=Path, required=True)
    apply.add_argument("--generated-attributes", type=Path, required=True)
    apply.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    refuse_real(str(args.annotations))
    rows = json.loads(args.annotations.read_text())
    if args.command == "extract":
        from renderpedes.gen.caption import run_captions

        files = defaultdict(list)
        for row in rows:
            if row["split"] == "train":
                files[row["id"]].append(row["file_path"])
        result = run_captions(dict(files), args.images, args.out,
                              prompt_module="renderpedes.captioner_v5", prompt_spec="V6",
                              batch_size=args.batch_size, count=0)
        print(json.dumps(result, indent=2))
        return

    bank = json.loads(BANK.read_text())
    check_bank(bank)
    attributes = {"synth": load_attributes(args.randperson_attributes),
                  "gen622": load_attributes(args.generated_attributes)}
    train, excluded, templates, _ = ensemble(rows, attributes, bank)
    if not train:
        parser.error("No training rows remain after applying the templates")
    output = train + [row for row in rows if row["split"] != "train"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"training_images": len(train), "excluded": excluded,
                      "template_lengths": length_report(templates, bank)}, indent=2))


if __name__ == "__main__":
    main()
