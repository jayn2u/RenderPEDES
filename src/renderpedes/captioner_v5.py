from __future__ import annotations

import hashlib
import inspect
import json
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

from renderpedes.caption_prompts import V5, PromptSpec, nominal_bounds


SPEC = V5
PROMPT_VERSION = SPEC.version
DEFAULT_MODEL = "gemma4:26b"
DEFAULT_HOST = "http://localhost:11434"
EXTRACT_TEMPERATURE = SPEC.extract_temperature
CAPTION_TEMPERATURE = SPEC.caption_temperature
EXTRACT_RETRIES = 3
CAPTION_RETRIES = 3

EXTRACT_PROMPT = SPEC.extract_prompt
CAPTION_PROMPT = SPEC.caption_prompt
STYLES = SPEC.styles
LENGTHS = SPEC.lengths
LENGTH_BOUNDS = SPEC.length_bounds

GENDERS = ("man", "woman", "unclear")
AGE_GROUPS = ("young", "middle-aged", "elderly", "unclear")
ORIENTATIONS = ("front", "back", "left", "right", "unclear")
BUILDS = ("slim", "medium", "heavy", "unclear")
TEXT_FIELDS = ("gender_cues", "hair", "upper", "lower", "shoes")
LIST_FIELDS = ("carried", "accessories")
REQUIRED = ("gender", "age_group", *TEXT_FIELDS, *LIST_FIELDS, "orientation", "build")
ALIASES = {
    "gender": {"male": "man", "female": "woman", "men": "man", "women": "woman"},
    "age_group": {"middle aged": "middle-aged", "middle_aged": "middle-aged", "middle-age": "middle-aged",
                  "middle age": "middle-aged", "adult": "unclear", "unknown": "unclear", "senior": "elderly",
                  "old": "elderly", "older": "elderly", "teen": "unclear", "teenager": "unclear", "teenage": "unclear",
                  "child": "unclear", "kid": "unclear"},
    "orientation": {"unknown": "unclear"},
    "build": {"unknown": "unclear", "average": "medium"},
}
EMPTY = ("", "none", "unclear", "n/a", "na", "unknown", "not visible")
POSE_FIELDS = ("orientation",)

PRONOUNS = {"man": "he", "woman": "she", "unclear": "they"}
AGE_ADJECTIVES = {"young": "young", "middle-aged": "middle-aged", "elderly": "elderly"}
DETERMINERS = ("the", "a", "this")
NEUTRAL_SUBJECTS = ("the pedestrian", "the person")
BANNED = re.compile(r"\b(image|photo|photograph|picture|camera|background|render(?:ed|ing)?|crop(?![\s-]+tops?\b))\b",
                    re.IGNORECASE)
GENDER_WORDS = {
    "man": frozenset({"man", "men", "mens", "male", "males", "boy", "boys", "gentleman", "gentlemen", "guy", "guys", "lad", "lads",
                      "he", "him", "his", "himself"}),
    "woman": frozenset({"woman", "women", "womens", "female", "females", "girl", "girls", "lady", "ladies",
                        "she", "her", "hers", "herself"}),
}
WORD = re.compile(r"[a-z]+")
PREAMBLE = re.compile(r"^\s*(?:(?:sure[,!.]?\s*)?(?:here you go\s*:|here(?:'s| is| you go)\b(?:[^:\n]*\b(?:captions?|descriptions?)\b"
                      r"[^:\n]*:|[^:\n]*:[ \t]*(?:\n|$))|(?:description|caption|answer)\s*:)|sure[,!.]\s*)\s*", re.IGNORECASE)
FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

COLOURS = {
    "black": "black", "white": "white", "grey": "grey", "gray": "grey", "red": "red", "blue": "blue",
    "navy": "blue", "green": "green", "olive": "green", "yellow": "yellow", "orange": "orange", "purple": "purple",
    "violet": "purple", "pink": "pink", "brown": "brown", "beige": "beige", "tan": "beige", "khaki": "beige",
    "cream": "white", "maroon": "red", "burgundy": "red", "silver": "grey", "gold": "yellow", "golden": "yellow",
    "blonde": "blond", "blond": "blond", "teal": "green", "turquoise": "blue",
}
CARRIED_ALIASES = {
    "bag": ("bag", "handbag", "purse", "tote", "satchel", "clutch"),
    "backpack": ("backpack", "rucksack", "knapsack"),
    "umbrella": ("umbrella",),
    "phone": ("phone", "smartphone", "cellphone"),
    "bottle": ("bottle",),
    "suitcase": ("suitcase", "luggage"),
    "box": ("box", "package", "parcel"),
    "paper": ("paper", "papers", "folder", "document", "documents", "book", "newspaper"),
    "cup": ("cup", "mug", "coffee"),
}
ACCESSORY_ALIASES = {
    "glasses": ("glasses", "sunglasses", "spectacles", "eyeglasses"),
    "hat": ("hat", "cap", "beanie", "beret", "hood", "hooded", "helmet"),
    "scarf": ("scarf", "shawl"),
    "belt": ("belt",),
    "watch": ("watch", "wristwatch"),
    "mask": ("mask",),
    "gloves": ("glove", "gloves", "mittens"),
    "headphones": ("headphones", "earphones", "headset", "earbuds"),
    "necklace": ("necklace", "chain", "pendant"),
    "bracelet": ("bracelet", "bangle"),
    "tie": ("tie", "necktie", "bowtie"),
    "earrings": ("earring", "earrings"),
}
ITEM_STOPWORDS = frozenset({"the", "and", "with", "small", "large", "big", "light", "dark", "pair", "worn", "held", "hand",
                            "shoulder", "over", "one", "his", "her", "their", "on", "of"})
HAIR_WORDS = frozenset({"hair", "haired", "ponytail", "bun", "braid", "braids", "bald", "curls", "curly"})
SHOE_WORDS = frozenset({"shoe", "shoes", "sneakers", "sneaker", "boots", "boot", "sandals", "sandal", "heels", "flats",
                        "loafers", "slippers", "trainers", "footwear", "flops", "mules", "clogs", "crocs", "pumps", "oxfords",
                        "brogues", "moccasins", "espadrilles", "wedges", "stilettos", "booties", "cleats"})
SHOE_PHRASE_SPLIT = re.compile(r"\bwith\b|\band\b|[,;(]")
MEDIUM_HAIR_WINDOW = 3
HAIR_MODIFIERS = frozenset({"length", "long", "dark", "light", "wavy", "straight", "thick", "soft", "loose", "silky"} | set(COLOURS))
HAIR_LINKS = frozenset({"of", "in", "is"})
SIZED_WORDS = frozenset({"sized", "size"})
SIZED_PERSON_WORDS = frozenset({"man", "woman", "person", "pedestrian", "figure", "frame", "body", "build", "height", "age"})
GARMENT_WORDS = frozenset({"shirt", "tshirt", "blouse", "top", "sweater", "jumper", "hoodie", "jacket", "coat", "vest", "dress", "skirt",
                           "pants", "trousers", "jeans", "shorts", "leggings", "suit", "cardigan", "parka", "raincoat", "uniform"})
PLURAL_GARMENTS = frozenset({"trousers", "pants", "jeans", "shorts", "leggings", "slacks", "joggers", "sweatpants", "tights",
                             "capris", "chinos", "overalls"})
MEDIUM_OBJECT_WORDS = GARMENT_WORDS | frozenset(alias for group in (CARRIED_ALIASES | ACCESSORY_ALIASES).values() for alias in group)
TOKEN = re.compile(r"[a-z]+|[^a-z\s'-]")


def _plural(word: str) -> str:
    if word.endswith("s"):
        return word
    return word + ("es" if word.endswith(("sh", "ch", "x")) else "s")


NEGATED_ITEMS = frozenset({word for group in (CARRIED_ALIASES | ACCESSORY_ALIASES).values() for word in group} |
                          {"carried", "item", "items", "accessory", "accessories", "shoes", "footwear", "object", "objects",
                           "belongings"})
NEGATED_ITEMS |= frozenset(_plural(word) for word in NEGATED_ITEMS)
NEGATED_ABSENCE = re.compile(
    r"(?:\b(?:(?:carr(?:y|ies|ying)|keeps?|keeping|holds?|holding|has|have|having|wears?|wearing|bears?)\s+nothing"
    r"|not\s+(?:carry|carries|carrying|wearing|wear|wears|holding|hold|holds)|empty[- ]hand(?:ed|s)|bagless"
    r"|nothing\s+(?:(?:is|was|are|were)\s+(?:being\s+)?(?:carried|held|worn)|(?:(?:is|was|are|were)\s+)?in\s+(?:(?:his|her|their|the)\s+)?hands?)"
    r"|(?:(?:his|her|their|the)\s+)?hands?\s+(?:is|are)\s+empty"
    r"|(?:no|without|none)\s+(?:(?:a|an|any|the|other|extra|visible)\s+)*(?:\w+\s+)?(?:" + "|".join(sorted(NEGATED_ITEMS)) + r")"
    r"|not\s+(?:have|has|having)\s+(?:(?:a|an|any|the)\s+)*(?:\w+\s+)?(?:anything|" + "|".join(sorted(NEGATED_ITEMS)) + r"))"
    r"|\w+n['\u2019]t\s+(?:(?:carry|carries|carrying|wearing|wear|wears|holding|hold|holds)\b"
    r"|(?:have|has|having)\s+(?:(?:a|an|any|the)\s+)*(?:\w+\s+)?(?:anything|" + "|".join(sorted(NEGATED_ITEMS)) + r")))\b",
    re.IGNORECASE)
COLOUR_FIELDS = ("hair", "upper", "lower", "shoes")
SLOT = re.compile(r"(\[[A-Z]+\])")
CLAUSE_START = re.compile(r"(?:[.;:]|,\s*and|\band)\s*$")
BOUNDARY = re.compile(r"^\s*[.;:]")
RELATIVE = re.compile(r"^[\s,;]*(?:who|which)\b")
LEADING_CONJ = re.compile(r"^[\s,;]*(?:and\b\s*)?")
SUBJECT_SLOTS = ("[SUBJECT]", "[PRONOUN]")
CONTENT_SLOTS = frozenset({"[HAIR]", "[UPPER]", "[LOWER]", "[SHOES]", "[CARRIED]", "[POSE]"})


class AttributeParseError(ValueError):
    pass


class CaptionError(RuntimeError):
    def __init__(self, message: str, kind: str = "", detail=None):
        super().__init__(message)
        self.kind, self.detail = kind, detail


def _norm(value):
    return value.strip().lower() if isinstance(value, str) else value


def _is_empty(value) -> bool:
    if isinstance(value, list):
        return not value
    return _norm(value) in EMPTY


def parse_attributes(raw: str) -> dict:
    fenced = FENCE.match(raw) if isinstance(raw, str) else None
    if fenced:
        raw = fenced.group(1)
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as error:
        raise AttributeParseError(f"not JSON: {error}") from error
    if not isinstance(data, dict):
        raise AttributeParseError("not a JSON object")
    missing = [key for key in REQUIRED if key not in data]
    if missing:
        raise AttributeParseError(f"missing keys: {missing}")
    result = {}
    for key, allowed in (("gender", GENDERS), ("age_group", AGE_GROUPS), ("orientation", ORIENTATIONS), ("build", BUILDS)):
        value = _norm(data[key])
        value = ALIASES.get(key, {}).get(value, value)
        if value not in allowed:
            raise AttributeParseError(f"{key}={data[key]!r} not in {allowed}")
        result[key] = value
    for key in TEXT_FIELDS:
        if not isinstance(data[key], str):
            raise AttributeParseError(f"{key} is not a string")
        result[key] = data[key].strip()
    for key in LIST_FIELDS:
        value = data[key]
        if isinstance(value, str):
            value = [] if _norm(value) in EMPTY else [value]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise AttributeParseError(f"{key} is not a list of strings")
        result[key] = [item.strip() for item in value if _norm(item) not in EMPTY]
    return result


def vote(labels, min_votes: int = 2) -> str:
    clear = [label for label in labels if label is not None and label != "unclear"]
    if len(clear) < min_votes:
        return "unclear"
    label, top = Counter(clear).most_common(1)[0]
    if 2 * top <= len(clear):
        return "unclear"
    return label


def field_colour(text) -> str | None:
    if not isinstance(text, str):
        return None
    for token in WORD.findall(text.lower()):
        if token in COLOURS:
            return COLOURS[token]
    return None


def carried_items(items, aliases_by_name: dict = CARRIED_ALIASES) -> frozenset[str]:
    found = set()
    for item in items or ():
        tokens = WORD.findall(item.lower())
        canonical = next((name for name, aliases in aliases_by_name.items() if any(token in aliases for token in tokens)), None)
        if canonical is None and tokens:
            canonical = tokens[-1]
        if canonical:
            found.add(canonical)
    return frozenset(found)


def _majority_share(labels: list) -> tuple[str | None, float | None]:
    clear = [label for label in labels if label is not None]
    if not clear:
        return None, None
    label, top = Counter(clear).most_common(1)[0]
    return label, top / len(clear)


def _mean_jaccard(sets: list[frozenset]) -> float | None:
    pairs = [(a, b) for index, a in enumerate(sets) for b in sets[index + 1:]]
    if not pairs:
        return None
    return sum(1.0 if not a and not b else len(a & b) / len(a | b) for a, b in pairs) / len(pairs)


def cross_crop_agreement(attributes: list[dict | None]) -> dict:
    present = [item for item in attributes if item is not None]
    report = {}
    for key in COLOUR_FIELDS:
        labels = [field_colour(item.get(key)) for item in present]
        majority, share = _majority_share(labels)
        report[f"{key}_colour"] = {"labels": labels, "majority": majority, "share": share,
                                   "clear": sum(label is not None for label in labels)}
    carried = [carried_items(item.get("carried")) for item in present]
    report["carried"] = {"labels": [sorted(items) for items in carried], "mean_jaccard": _mean_jaccard(carried),
                         "clear": len(carried)}
    accessories = [carried_items(item.get("accessories"), ACCESSORY_ALIASES) for item in present]
    report["accessories"] = {"labels": [sorted(items) for items in accessories], "mean_jaccard": _mean_jaccard(accessories),
                             "clear": len(accessories)}
    return report


def vote_identity(attributes: list[dict | None]) -> dict:
    present = [item for item in attributes if item is not None]
    genders = [item["gender"] for item in present]
    ages = [item["age_group"] for item in present]
    clear = [gender for gender in genders if gender != "unclear"]
    return {
        "gender": vote(genders),
        "age_group": vote(ages),
        "gender_labels": genders,
        "age_labels": ages,
        "build_labels": [item["build"] for item in present],
        "crops": len(attributes),
        "failed_crops": len(attributes) - len(present),
        "gender_unanimous": bool(clear) and len(clear) == len(attributes) and len(set(clear)) == 1,
        "gender_clear_agree": len(set(clear)) <= 1,
        "agreement": cross_crop_agreement(attributes),
    }


def sample_subject(gender: str, age_group: str, rng: random.Random, age_p: float = 0.5) -> str:
    if gender == "unclear":
        return rng.choice(NEUTRAL_SUBJECTS)
    determiner = rng.choice(DETERMINERS)
    adjective = AGE_ADJECTIVES.get(age_group)
    if adjective and rng.random() < age_p:
        return f"{determiner} {adjective} {gender}"
    return f"{determiner} {gender}"


def prompt_attributes(attributes: dict, voted: dict, include_pose: bool = True, omit: tuple[str, ...] = ()) -> dict:
    result = {}
    for key, value in attributes.items():
        if key in ("gender_cues", "gender", "age_group") or key in omit or _is_empty(value):
            continue
        if key in POSE_FIELDS and not include_pose:
            continue
        result[key] = value
    if voted["gender"] != "unclear":
        result["gender"] = voted["gender"]
    if voted["age_group"] != "unclear" and "age_group" not in omit:
        result["age_group"] = voted["age_group"]
    return result


@dataclass(frozen=True, slots=True)
class CaptionPlan:
    slot: int
    subject: str
    length: str
    style: str
    seed: int
    include_pose: bool = True


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _weighted_pick(options: list[str], spec: PromptSpec, rng: random.Random) -> str:
    weights = [spec.weight(option) for option in options]
    return rng.choices(options, weights=weights, k=1)[0]


def _caption_words(value) -> list[str]:
    text = re.sub(r"[,()]", " ", str(value))
    return re.findall(r"[a-z0-9'-]+", re.sub(r"\s+", " ", text.strip().lower()))


def _caption_item(value) -> str:
    words = _caption_words(value)
    if not words:
        return ""
    if words[0] not in {"a", "an", "the"} and not words[-1].endswith("s"):
        words.insert(0, "a")
    return " ".join(words)


def caption_phrase(field: str, value) -> str:
    field = field.strip().strip("[]").upper()
    if field == "CARRIED":
        values = value if isinstance(value, list) else [value]
        items = [_caption_item(item) for item in values if _caption_item(item)]
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        if len(items) == 2:
            return " and ".join(items)
        return ", ".join(items[:-1]) + " and " + items[-1]
    words = _caption_words(value)
    if not words:
        return ""
    if field == "HAIR" and not set(words) & HAIR_WORDS:
        words.append("hair")
    elif field == "SHOES" and not set(words) & SHOE_WORDS:
        words.append("shoes")
    elif field in {"UPPER", "LOWER"}:
        nouns = set(words) & (GARMENT_WORDS | PLURAL_GARMENTS)
        if not nouns:
            words.append("top" if field == "UPPER" else "pants")
            nouns = {words[-1]}
        if words[0] not in {"a", "an", "the"} and not nouns <= PLURAL_GARMENTS:
            words.insert(0, "a")
    return " ".join(words)


def estimated_words(style: str, subject: str, voted: dict, include_pose: bool, attributes: dict, spec: PromptSpec) -> int:
    listed = prompt_attributes(attributes, voted, include_pose, spec.omit_fields)
    gender = voted["gender"]
    template = style_text(style, subject, gender, spec, listed).removeprefix(spec.pattern_rule)
    phrases = {"[SUBJECT]": subject, "[PRONOUN]": PRONOUNS[gender]}
    phrases.update({f"[{key.upper()}]": caption_phrase(key.upper(), value) if key in {"hair", "upper", "lower", "shoes"}
                    else str(value) if not isinstance(value, list) else " and ".join(value)
                    for key, value in listed.items()})
    carried = list(listed.get("carried") or []) + list(listed.get("accessories") or [])
    phrases["[CARRIED]"] = caption_phrase("CARRIED", carried)
    for slot in ("[HAIR]", "[UPPER]", "[LOWER]", "[SHOES]", "[CARRIED]", "[POSE]"):
        template = template.replace(slot, phrases.get(slot, ""))
    return len(template.split())


@dataclass(frozen=True, slots=True)
class BandChoice:
    sampled: str
    length: str
    style: str
    estimate: int
    fallback: bool


def choose_length(spec: PromptSpec, sampled: str, estimate: int) -> str:
    nominal = nominal_bounds(spec.lengths)
    reachable = [length for length in spec.lengths if nominal[length][0] <= estimate <= nominal[length][1]]
    if reachable:
        target = spec.lengths.index(sampled)
        return min(reachable, key=lambda length: (abs(spec.lengths.index(length) - target), spec.lengths.index(length)))
    return min(spec.lengths, key=lambda length: (nominal[length][0] - estimate if estimate < nominal[length][0] else estimate - nominal[length][1],
                                                 spec.lengths.index(length)))


def plan_band(file_path: str, slot: int, seed: int, options: list[str], subject: str, voted: dict, include_pose: bool,
              attributes: dict, spec: PromptSpec) -> BandChoice:
    sampled = random.Random(stable_seed(seed, file_path, "length", slot)).choice(spec.lengths)
    estimates = {style: estimated_words(style, subject, voted, include_pose, attributes, spec) for style in options}
    low, high = nominal_bounds(spec.lengths)[sampled]
    margin = spec.length_margin
    fits = [style for style in options if low + margin <= estimates[style] <= high - margin]
    style_rng = random.Random(stable_seed(seed, file_path, "style", slot))
    if fits:
        style = _weighted_pick(fits, spec, style_rng)
        return BandChoice(sampled, sampled, style, estimates[style], False)
    style = _weighted_pick(options, spec, style_rng)
    return BandChoice(sampled, choose_length(spec, sampled, estimates[style]), style, estimates[style], True)


def plan_captions(file_path: str, voted: dict, seed: int = 0, count: int = 2, spec: PromptSpec = SPEC,
                  attributes: dict | None = None) -> list[CaptionPlan]:
    plans = []
    used: set[str] = set()
    for slot in range(count):
        include_pose = random.Random(stable_seed(seed, file_path, "pose", slot)).random() < spec.include_pose_p
        options = [style for style in sorted(spec.styles) if style not in used
                   and (include_pose or style not in spec.pose_styles) and spec.weight(style) > 0]
        subject = sample_subject(voted["gender"], voted["age_group"], random.Random(stable_seed(seed, file_path, "subject", slot)),
                                 spec.age_adjective_p)
        if spec.length_by_content and attributes is not None:
            choice = plan_band(file_path, slot, seed, options, subject, voted, include_pose, attributes, spec)
            style, length = choice.style, choice.length
        else:
            style = _weighted_pick(options, spec, random.Random(stable_seed(seed, file_path, "style", slot)))
            length = random.Random(stable_seed(seed, file_path, "length", slot)).choice(spec.lengths)
        used.add(style)
        plans.append(CaptionPlan(slot, subject, length, style, stable_seed(seed, file_path, "caption", slot), include_pose))
    return plans


def pose_phrase(listed: dict, spec: PromptSpec) -> str:
    return dict(spec.pose_phrases).get(listed.get("orientation", ""), "")


def absent_slots(listed: dict, spec: PromptSpec) -> frozenset[str]:
    absent = {"[HAIR]": "hair" not in listed, "[SHOES]": "shoes" not in listed,
              "[CARRIED]": not listed.get("carried") and not listed.get("accessories"), "[POSE]": not pose_phrase(listed, spec)}
    return frozenset(slot for slot, missing in absent.items() if missing)


WEAR_VERBS = {"carries": "wears", "carry": "wear", "carrying": "wearing", "carried": "worn", "keeps": "wears", "keep": "wear"}
CARRY_VERB = re.compile(r"\b(" + "|".join(WEAR_VERBS) + r")\b", re.IGNORECASE)


def wear_verbs(lead: str) -> str:
    return CARRY_VERB.sub(lambda match: WEAR_VERBS[match.group(0).lower()].capitalize() if match.group(0)[0].isupper()
                          else WEAR_VERBS[match.group(0).lower()], lead)


def accessories_only(listed: dict) -> bool:
    return not listed.get("carried") and bool(listed.get("accessories"))


def caption_retries(spec: PromptSpec) -> int:
    return CAPTION_RETRIES if spec.caption_retries is None else spec.caption_retries


def _lead_core(lead: str) -> str:
    return re.sub(r"[^a-z ]", "", lead.lower()).strip()


def render_pattern(pattern: str, absent, pose: str = "", wear: bool = False) -> str:
    parts = SLOT.split(pattern)
    items, pending, gap, relative = [], None, False, False
    for lead, slot in zip(parts[0::2], parts[1::2]):
        core = _lead_core(lead)
        pure = core in ("", "and")
        if slot in absent:
            previous = items[-1][0] if items and items[-1][1] not in SUBJECT_SLOTS else ""
            if "and" not in previous.split() and not RELATIVE.match(previous) and ((core == "and" and previous.strip() == ",")
                                                  or (core.startswith("and ") and previous.lstrip().startswith(","))):
                items[-1][0] = " and" + previous.lstrip()[1:]
            if ((not pure and not BOUNDARY.match(lead)) or lead.lstrip().startswith(":")) and not (pending and core.startswith("and")):
                pending = lead
            relative = relative or bool(re.match(r"^\s*,\s*(?:who|which)\b", lead))
            gap = True
            continue
        after_subject = not items or items[-1][1] in SUBJECT_SLOTS
        stripped = LEADING_CONJ.sub("", lead)
        if BOUNDARY.match(lead) or slot in SUBJECT_SLOTS:
            lead = "" if not items and pure else lead
        elif slot == "[POSE]":
            lead = " " if gap and after_subject and pure else lead
        elif pending is not None and pure:
            lead = LEADING_CONJ.sub("", pending) if after_subject else pending
            lead = lead if not after_subject or lead.startswith(":") else " " + lead
        elif relative and after_subject and not RELATIVE.match(lead):
            lead = ", who " + stripped
        elif gap and after_subject and stripped and lead != stripped:
            lead = " " + stripped
        elif not items and pure:
            lead = ""
        pending, gap, relative = None, False, False
        items.append([wear_verbs(lead) if wear and slot == "[CARRIED]" else lead, slot])
    starts = [0] + [index for index, (lead, slot) in enumerate(items) if index and slot in SUBJECT_SLOTS and CLAUSE_START.search(lead)]
    kept, dropped_head, carry = [], False, ""
    for begin, end in zip(starts, starts[1:] + [len(items)]):
        chunk = items[begin:end]
        if any(slot in CONTENT_SLOTS for _, slot in chunk):
            if dropped_head and not kept:
                chunk[0] = ["", "[SUBJECT]"]
            chunk[0][0] = carry + chunk[0][0]
            carry = ""
            kept += chunk
        elif begin == 0:
            dropped_head = True
        elif chunk[0][1] == "[SUBJECT]" and [slot for _, slot in items].count("[SUBJECT]") == 1:
            chunk[0][0] = carry + chunk[0][0]
            carry = ""
            kept += chunk[:1]
        else:
            carry += chunk[0][0][:CLAUSE_START.search(chunk[0][0]).start()]
    text = "".join(lead + slot for lead, slot in kept) + carry + parts[-1]
    text = text.strip().replace("[POSE]", pose)
    return text[:1].upper() + text[1:]


def style_text(style: str, subject: str, gender: str, spec: PromptSpec = SPEC, listed: dict | None = None) -> str:
    text = spec.styles[style]
    if spec.pattern_rule and listed is not None:
        absent = absent_slots(listed, spec)
        if "[POSE]" in absent and "[POSE]" in text:
            plain = sorted(name for name in spec.styles if name not in spec.pose_styles)
            text = spec.styles[plain[stable_seed("pose-fallback", style) % len(plain)]]
        text = spec.pattern_rule + render_pattern(text.removeprefix(spec.pattern_rule), absent, pose_phrase(listed, spec), accessories_only(listed))
    return text.replace("{SUBJECT_CAP}", subject[:1].upper() + subject[1:]).replace("{PRONOUN}", PRONOUNS[gender])


def caption_prompt(plan: CaptionPlan, attributes: dict, voted: dict, spec: PromptSpec = SPEC) -> str:
    rules = (spec.pose_on if plan.include_pose else spec.pose_off)
    if voted["gender"] == "unclear":
        rules += spec.unclear_gender_rule
    listed = prompt_attributes(attributes, voted, plan.include_pose, spec.omit_fields)
    return (spec.caption_prompt.replace("{LENGTH}", plan.length)
            .replace("{ATTRIBUTES}", json.dumps(listed, ensure_ascii=False))
            .replace("{STYLE}", style_text(plan.style, plan.subject, voted["gender"], spec, listed))
            .replace("{SUBJECT}", plan.subject)
            .replace("{RULES}", rules))


def clean_caption(text: str) -> str:
    text = text.strip()
    while True:
        stripped = PREAMBLE.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped.strip()
    return " ".join(text.strip('"').strip().split())


def gendered_words(text: str) -> dict[str, set[str]]:
    tokens = set(WORD.findall(text.lower()))
    return {gender: tokens & words for gender, words in GENDER_WORDS.items()}


def check_gender(text: str, gender: str) -> None:
    found = gendered_words(text)
    if gender == "unclear":
        wrong = found["man"] | found["woman"]
    else:
        wrong = found["woman" if gender == "man" else "man"]
    if wrong:
        raise CaptionError(f"gendered words {sorted(wrong)} contradict voted gender {gender!r}: {text!r}", "forbidden", sorted(wrong))


def item_mentioned(item: str, tokens: set[str]) -> bool:
    words = [word for word in WORD.findall(item.lower()) if len(word) > 2 and word not in COLOURS and word not in ITEM_STOPWORDS]
    aliases = {alias for key, group in (CARRIED_ALIASES | ACCESSORY_ALIASES).items() for alias in group
               if any(word == key or word in group for word in words)}
    return bool(tokens & (set(words) | aliases))


def shoes_mentioned(tokens: set[str], shoes: str) -> bool:
    if tokens & SHOE_WORDS:
        return True
    words = WORD.findall(SHOE_PHRASE_SPLIT.split(shoes.lower())[0])
    head = words[-1] if words else ""
    if len(head) < 3 or head in COLOURS or head in ITEM_STOPWORDS:
        return False
    return bool(tokens & {head, head + "s", head.rstrip("s")})


def missing_mentions(text: str, attributes: dict, gender: str | None, required: tuple[str, ...]) -> list[str]:
    tokens = set(WORD.findall(text.lower()))
    missing = []
    if "gender" in required and gender in ("man", "woman") and not gendered_words(text)[gender]:
        missing.append("gender")
    if "hair" in required and not _is_empty(attributes.get("hair", "")) and not tokens & HAIR_WORDS:
        missing.append("hair")
    if "shoes" in required and not _is_empty(attributes.get("shoes", "")) and not shoes_mentioned(tokens, attributes["shoes"]):
        missing.append("shoes")
    for field in ("carried", "accessories"):
        if field in required:
            missing += [f"{field}:{item}" for item in attributes.get(field, []) or [] if not item_mentioned(item, tokens)]
    return missing


def hair_medium(words: list[str], index: int) -> bool:
    if words[index] != "medium":
        return False
    following = words[index + 1:index + 2]
    if following and following[0] in ("build", "height"):
        return False
    for token in words[index + 1:index + 1 + MEDIUM_HAIR_WINDOW]:
        if token in HAIR_WORDS:
            return True
        if token not in HAIR_MODIFIERS:
            break
    before = words[max(index - 2, 0):index]
    attached = bool(before[-1:]) and (before[-1] in HAIR_WORDS or (len(before) == 2 and before[0] in HAIR_WORDS and before[1] in HAIR_LINKS))
    return attached and following in (["length"], ["long"])


def sized_object(words: list[str], index: int) -> bool:
    if words[index] != "medium" or words[index + 1:index + 2] == [] or words[index + 1] not in SIZED_WORDS:
        return False
    noun = words[index + 2:index + 3]
    return bool(noun) and noun[0].isalpha() and noun[0] not in HAIR_WORDS and noun[0] not in SIZED_PERSON_WORDS


def medium_shade_or_object(words: list[str], index: int) -> bool:
    if words[index] != "medium":
        return False
    following = words[index + 1:index + 2]
    return bool(following) and (following[0] in COLOURS or following[0] in MEDIUM_OBJECT_WORDS)


def check_planned_words(text: str, plan: CaptionPlan, spec: PromptSpec) -> None:
    words = TOKEN.findall(text.lower())
    tokens = set(words)
    if not plan.include_pose and tokens & set(spec.pose_off_words):
        found = sorted(tokens & set(spec.pose_off_words))
        raise CaptionError(f"pose words {found} in a pose-off caption: {text!r}", "forbidden", found)
    subject = set(WORD.findall(plan.subject.lower()))
    unplanned = {word for index, word in enumerate(words) if word in spec.build_age_words and word not in subject
                 and not hair_medium(words, index) and not sized_object(words, index) and not medium_shade_or_object(words, index)}
    if unplanned:
        raise CaptionError(f"unplanned build or age words {sorted(unplanned)}: {text!r}", "forbidden", sorted(unplanned))


def check_negated_absence(text: str) -> None:
    found = NEGATED_ABSENCE.search(text)
    if found:
        raise CaptionError(f"negated absence {found.group(0)!r}: {text!r}", "negation", found.group(0))


def validate_caption(text: str, length: str, gender: str | None = None, spec: PromptSpec = SPEC,
                     plan: CaptionPlan | None = None, attributes: dict | None = None) -> str:
    low, high = spec.length_bounds[length]
    words = len(text.split())
    if not low <= words <= high:
        raise CaptionError(f"{words} words outside {low}-{high} for {length}: {text!r}", "words", {"count": words, "low": low, "high": high})
    banned = BANNED.search(text)
    if banned:
        raise CaptionError(f"mentions {banned.group(0)!r}: {text!r}", "forbidden", [banned.group(0).lower()])
    if gender is not None:
        check_gender(text, gender)
    if plan is not None:
        check_planned_words(text, plan, spec)
    if spec.reject_negated_absence:
        check_negated_absence(text)
    if attributes is not None and spec.require_mentions:
        missing = missing_mentions(text, attributes, gender, spec.require_mentions)
        if missing:
            raise CaptionError(f"missing required mentions {missing}: {text!r}", "missing", missing)
    return text


def mention_coverage(text: str, attributes: dict) -> dict[str, bool]:
    tokens = set(WORD.findall(text.lower()))
    colours = {COLOURS[token] for token in tokens if token in COLOURS}
    coverage = {}
    if not _is_empty(attributes.get("hair", "")):
        coverage["hair"] = bool(tokens & HAIR_WORDS)
    for key in COLOUR_FIELDS:
        colour = field_colour(attributes.get(key))
        if colour is not None:
            coverage[f"{key}_colour"] = colour in colours or (colour == "blond" and bool({"blond", "blonde"} & tokens))
    if not _is_empty(attributes.get("shoes", "")):
        coverage["shoes"] = shoes_mentioned(tokens, attributes["shoes"])
    items = carried_items(attributes.get("carried"))
    if items:
        coverage["carried"] = all(tokens & set(CARRIED_ALIASES.get(item, (item,))) for item in items)
    accessories = carried_items(attributes.get("accessories"), ACCESSORY_ALIASES)
    if accessories:
        coverage["accessories"] = all(tokens & set(ACCESSORY_ALIASES.get(item, (item,))) for item in accessories)
    return coverage


def parse_code_digest() -> str:
    functions = (_norm, _is_empty, parse_attributes, carried_items, clean_caption, item_mentioned, missing_mentions,
                 check_planned_words, check_gender, validate_caption, shoes_mentioned, hair_medium, sized_object, medium_shade_or_object, check_negated_absence, render_pattern, absent_slots,
                 prompt_attributes, retry_correction, write_caption, wear_verbs, accessories_only, caption_retries,
                 stable_seed, _weighted_pick, _caption_words, _caption_item, caption_phrase, estimated_words, choose_length, plan_band, plan_captions, pose_phrase, style_text)
    return hashlib.sha256("".join(inspect.getsource(function) for function in functions).encode()).hexdigest()[:16]


def rules_digest() -> str:
    rules = {
        "aliases": ALIASES, "empty": EMPTY, "enums": [GENDERS, AGE_GROUPS, ORIENTATIONS, BUILDS], "banned": BANNED.pattern,
        "gender_words": {key: sorted(words) for key, words in GENDER_WORDS.items()}, "preamble": PREAMBLE.pattern,
        "fence": FENCE.pattern, "retries": [EXTRACT_RETRIES, CAPTION_RETRIES], "subjects": [DETERMINERS, NEUTRAL_SUBJECTS],
        "fields": {"text": TEXT_FIELDS, "list": LIST_FIELDS, "required": REQUIRED, "pose": POSE_FIELDS, "colour": COLOUR_FIELDS},
        "parse_code": parse_code_digest(), "carried_aliases": CARRIED_ALIASES, "accessory_aliases": ACCESSORY_ALIASES,
        "item_stopwords": sorted(ITEM_STOPWORDS), "hair_words": sorted(HAIR_WORDS), "shoe_words": sorted(SHOE_WORDS), "plural_garments": sorted(PLURAL_GARMENTS),
        "negated_absence": NEGATED_ABSENCE.pattern, "medium_hair_window": MEDIUM_HAIR_WINDOW, "hair_modifiers": sorted(HAIR_MODIFIERS), "hair_links": sorted(HAIR_LINKS),
        "sized": [sorted(SIZED_WORDS), sorted(SIZED_PERSON_WORDS)], "medium_objects": sorted(MEDIUM_OBJECT_WORDS), "token": TOKEN.pattern, "wear_verbs": WEAR_VERBS, "shoe_phrase": SHOE_PHRASE_SPLIT.pattern,
    }
    return hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class OllamaClient:
    model: str = DEFAULT_MODEL
    host: str = DEFAULT_HOST
    num_ctx: int = 4096
    timeout: float = 300.0
    keep_alive: str = "10m"
    extra_options: dict = field(default_factory=dict)

    def generate(self, prompt: str, image_b64: str, *, temperature: float, seed: int, json_format: bool = False) -> dict:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature, "seed": seed, "num_ctx": self.num_ctx, **self.extra_options},
        }
        if json_format:
            payload["format"] = "json"
        request = urllib.request.Request(f"{self.host.rstrip('/')}/api/generate", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())

    def unload(self) -> None:
        payload = {"model": self.model, "keep_alive": 0, "prompt": "", "stream": False}
        request = urllib.request.Request(f"{self.host.rstrip('/')}/api/generate", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            response.read()


TRANSPORT_ERRORS = (urllib.error.URLError, OSError, KeyError, json.JSONDecodeError)


def _usage(response: dict) -> dict:
    return {key: response.get(key) for key in ("prompt_eval_count", "eval_count", "total_duration", "load_duration")}


def _backoff(attempt: int, retries: int) -> None:
    if attempt < retries:
        time.sleep(2 ** attempt)


def extract_attributes(client: OllamaClient, image_b64: str, file_path: str, seed: int = 0,
                       retries: int = EXTRACT_RETRIES, spec: PromptSpec = SPEC) -> dict:
    attempts = []
    for attempt in range(retries + 1):
        started = time.perf_counter()
        try:
            response = client.generate(spec.extract_prompt, image_b64, temperature=spec.extract_temperature,
                                       seed=stable_seed(seed, file_path, "extract", attempt), json_format=True)
            raw = response["response"]
        except TRANSPORT_ERRORS as error:
            attempts.append({"ok": False, "error": f"transport: {error}", "seconds": time.perf_counter() - started})
            _backoff(attempt, retries)
            continue
        try:
            attributes = parse_attributes(raw)
        except AttributeParseError as error:
            attempts.append({"ok": False, "error": str(error), "raw": raw, "seconds": time.perf_counter() - started,
                             **_usage(response)})
            continue
        attempts.append({"ok": True, "raw": raw, "seconds": time.perf_counter() - started, **_usage(response)})
        return {"file_path": file_path, "attributes": attributes, "attempts": attempts}
    return {"file_path": file_path, "attributes": None, "attempts": attempts, "failed": True}


def mention_hints(missing: list[str], plan: CaptionPlan, listed: dict) -> list[str]:
    hints = []
    for name in missing:
        field, _, item = name.partition(":")
        if field == "shoes":
            hints.append(f"Name the shoes ({listed['shoes']}).")
        elif field == "hair":
            hints.append(f"Mention the hair ({listed['hair']}).")
        elif field == "gender":
            hints.append(f"Refer to the person as \"{plan.subject}\".")
        else:
            hints.append(f"Mention the {item}.")
    return hints


def retry_correction(error: CaptionError, text: str, plan: CaptionPlan, listed: dict, gender: str | None, spec: PromptSpec) -> str:
    parts = []
    if error.kind == "words":
        count, low = error.detail["count"], error.detail["low"]
        target = f"{plan.length.split()[0]} words"
        if count < low:
            parts.append(f"Your last description had {count} words; write {target}, adding detail from the image about the listed items.")
        else:
            parts.append(f"Your last description had {count} words; write {target}, keeping to the listed items.")
    elif error.kind == "forbidden":
        words = error.detail
        parts.append(f"Do not use the word{'s' if len(words) > 1 else ''} {', '.join(words)}.")
    elif error.kind == "negation":
        parts.append("Do not say what the person does not have or carry.")
    missing = error.detail if error.kind == "missing" else missing_mentions(text, listed, gender, spec.require_mentions)
    return " ".join(parts + mention_hints(missing, plan, listed))


def write_caption(client: OllamaClient, image_b64: str, plan: CaptionPlan, attributes: dict, voted: dict,
                  retries: int | None = None, spec: PromptSpec = SPEC) -> dict:
    retries = caption_retries(spec) if retries is None else retries
    prompt = caption_prompt(plan, attributes, voted, spec)
    listed = prompt_attributes(attributes, voted, plan.include_pose, spec.omit_fields)
    attempts = []
    correction = ""
    for attempt in range(retries + 1):
        started = time.perf_counter()
        used = {"correction": correction} if correction else {}
        try:
            response = client.generate(f"{prompt}\n\n{correction}" if correction else prompt, image_b64,
                                       temperature=spec.caption_temperature, seed=plan.seed + attempt)
            raw = response["response"]
        except TRANSPORT_ERRORS as error:
            attempts.append({"ok": False, "error": f"transport: {error}", "seconds": time.perf_counter() - started, **used})
            _backoff(attempt, retries)
            continue
        try:
            text = validate_caption(clean_caption(raw), plan.length, voted["gender"], spec, plan, listed)
        except CaptionError as error:
            attempts.append({"ok": False, "error": str(error), "raw": raw, "seconds": time.perf_counter() - started,
                             **used, **_usage(response)})
            if spec.corrective_retry:
                correction = retry_correction(error, clean_caption(raw), plan, listed, voted["gender"], spec)
            continue
        attempts.append({"ok": True, "seconds": time.perf_counter() - started, **used, **_usage(response)})
        return {"text": text, "raw": raw, "prompt": prompt, "attempts": attempts}
    last = next((item["raw"] for item in reversed(attempts) if item.get("raw")), None)
    return {"text": None, "raw": last, "prompt": prompt, "attempts": attempts, "failed": True}
