from __future__ import annotations

import re
from collections import defaultdict

from .spec import ATTRIBUTES

COLOR_WORDS = {
    "black": "black", "white": "white", "gray": "gray", "grey": "gray", "silver": "gray", "charcoal": "gray",
    "red": "red", "maroon": "red", "burgundy": "red", "crimson": "red", "scarlet": "red",
    "blue": "blue", "navy": "blue", "denim": "blue", "teal": "blue", "turquoise": "blue",
    "green": "green", "olive": "green", "yellow": "yellow", "gold": "yellow", "mustard": "yellow",
    "orange": "orange", "pink": "pink", "magenta": "pink", "purple": "purple", "violet": "purple", "lavender": "purple", "lilac": "purple",
    "brown": "brown", "beige": "beige", "tan": "beige", "khaki": "beige", "cream": "beige",
}
HAIR_COLOR_WORDS = {
    "black": "black", "dark": "black", "brown": "brown", "brunette": "brown", "blonde": "blonde", "blond": "blonde",
    "gray": "gray", "grey": "gray", "white": "gray", "silver": "gray", "red": "red", "auburn": "red", "ginger": "red",
}
TOP_WORDS = (
    ("polo shirt", "polo shirt"), ("polo", "polo shirt"), ("t-shirt", "t-shirt"), ("t shirt", "t-shirt"), ("tshirt", "t-shirt"), ("tee", "t-shirt"),
    ("tank top", "tank top"), ("sleeveless top", "tank top"), ("camisole", "tank top"), ("hooded sweatshirt", "hoodie"), ("hoodie", "hoodie"),
    ("sweatshirt", "sweater"), ("sweater", "sweater"), ("jumper", "sweater"), ("cardigan", "sweater"), ("pullover", "sweater"),
    ("button-up shirt", "shirt"), ("button-down shirt", "shirt"), ("shirt", "shirt"), ("blouse", "blouse"), ("dress", "dress"),
    ("windbreaker", "jacket"), ("blazer", "jacket"), ("jacket", "jacket"), ("parka", "coat"), ("overcoat", "coat"), ("trench coat", "coat"), ("coat", "coat"),
)
BOTTOM_WORDS = (
    ("sweatpants", "sweatpants"), ("joggers", "sweatpants"), ("track pants", "sweatpants"), ("jeans", "jeans"),
    ("trousers", "trousers"), ("pants", "trousers"), ("slacks", "trousers"), ("chinos", "trousers"),
    ("shorts", "shorts"), ("skirt", "skirt"), ("leggings", "leggings"), ("tights", "leggings"),
)
SHOE_WORDS = (
    ("high heels", "heels"), ("heels", "heels"), ("pumps", "heels"), ("stilettos", "heels"),
    ("dress shoes", "dress shoes"), ("leather shoes", "dress shoes"), ("formal shoes", "dress shoes"), ("loafers", "dress shoes"), ("oxfords", "dress shoes"),
    ("running shoes", "sneakers"), ("athletic shoes", "sneakers"), ("tennis shoes", "sneakers"), ("sneakers", "sneakers"), ("trainers", "sneakers"),
    ("boots", "boots"), ("sandals", "sandals"), ("flip-flops", "sandals"), ("ballet flats", "flats"), ("flats", "flats"), ("slip-ons", "flats"), ("shoes", None),
)
BAG_WORDS = (
    ("backpack", "backpack"), ("rucksack", "backpack"), ("shoulder bag", "shoulder bag"), ("crossbody bag", "shoulder bag"), ("cross-body bag", "shoulder bag"),
    ("messenger bag", "shoulder bag"), ("sling bag", "shoulder bag"), ("handbag", "handbag"), ("purse", "handbag"), ("clutch", "handbag"),
    ("plastic bag", "plastic bag"), ("shopping bag", "plastic bag"), ("carrier bag", "plastic bag"), ("suitcase", "suitcase"), ("luggage", "suitcase"),
    ("tote bag", "shoulder bag"), ("tote", "shoulder bag"), ("bag", None),
)
NO_BAG = re.compile(r"\b(no bag|no bags|without (a |any )?bags?|not carrying|carries nothing|carrying nothing|empty[- ]handed|nothing in (his|her|their) hands?)\b")
ACCESSORY_WORDS = (
    ("sunglasses", "sunglasses"), ("shades", "sunglasses"), ("eyeglasses", "glasses"), ("spectacles", "glasses"), ("glasses", "glasses"),
    ("baseball cap", "cap"), ("cap", "cap"), ("beanie", "hat"), ("fedora", "hat"), ("hat", "hat"), ("scarf", "scarf"), ("umbrella", "umbrella"),
)
GENDER = {"man": "man", "men": "man", "male": "man", "guy": "man", "gentleman": "man", "boy": "man", "he": "man", "his": "man", "him": "man",
          "woman": "woman", "women": "woman", "female": "woman", "lady": "woman", "girl": "woman", "she": "woman", "her": "woman"}
AGE = ((r"\b(teen|teenage|teenager|boy|girl|adolescent)\b", "teenage"), (r"\bmiddle[- ]aged\b", "middle-aged"),
       (r"\b(elderly|old|older|senior|aged|grandfather|grandmother)\b", "elderly"), (r"\b(young|youthful)\b", "young adult"))
BUILD = ((r"\b(slim|thin|slender|skinny|lean|petite)\b", "slim"), (r"\b(heavyset|heavy[- ]set|heavy|stocky|overweight|chubby|plump|portly|large|burly|stout)\b", "heavyset"),
         (r"\b(average|medium|normal|regular)[- ](build|frame|figure|weight)\b", "average"))
HAIR_LENGTH = ((r"\bbald\b|\bshaved head\b", "bald"), (r"\b(medium[- ]length|shoulder[- ]length|chin[- ]length|mid[- ]length|medium)\b[^.,;]{0,25}\bhair\b", "medium-length"),
               (r"\b(short|cropped|buzz[- ]cut|close[- ]cropped)\b[^.,;]{0,25}\bhair\b", "short"), (r"\blong\b[^.,;]{0,25}\bhair\b", "long"),
               (r"\b(ponytail|bun)\b", "long"))


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()


def _find_nouns(text: str, table) -> list[tuple[int, int, str | None]]:
    found, taken = [], []
    for phrase, value in table:
        for match in re.finditer(rf"\b{re.escape(phrase)}\b", text):
            span = match.span()
            if any(span[0] < end and start < span[1] for start, end in taken):
                continue
            taken.append(span)
            found.append((span[0], span[1], value))
    return sorted(found)


def _colors_before(text: str, start: int, words: dict[str, str] = COLOR_WORDS, window: int = 5) -> set[str]:
    prefix = re.split(r"[,;:.]|\b(?:and|over|with|under|plus|paired|wearing|wears|in|on|of|has|is|carrying|carries|holding)\b", text[:start])[-1]
    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", prefix)[-window:]
    colors = set()
    for token in tokens:
        for part in token.split("-"):
            if part in words:
                colors.add(words[part])
    return colors


def _first(text: str, patterns) -> str | None:
    hits = []
    for pattern, value in patterns:
        match = re.search(pattern, text)
        if match:
            hits.append((match.start(), value))
    return min(hits)[1] if hits else None


def extract(caption: str) -> dict:
    text = normalize(caption)
    out: dict = {name: None for name in ATTRIBUTES}
    out["bag_present"] = None
    out["accessory_present"] = None
    genders = [GENDER[token] for token in re.findall(r"[a-z]+", text) if token in GENDER]
    if genders:
        out["gender"] = genders[0]
    out["age"] = _first(text, AGE)
    out["build"] = _first(text, BUILD)
    out["hair_length"] = _first(text, HAIR_LENGTH)
    hair = re.search(r"\bhair\b", text)
    if hair:
        colors = _colors_before(text, hair.start(), HAIR_COLOR_WORDS, window=4)
        if colors:
            out["hair_color"] = sorted(colors)
    tops = _find_nouns(text, TOP_WORDS)
    if tops:
        start, _, value = tops[0]
        out["top_type"] = [value for _, _, value in tops]
        colors = _colors_before(text, start)
        if colors:
            out["top_color"] = sorted(colors)
    bottoms = _find_nouns(text, BOTTOM_WORDS)
    if bottoms:
        start, _, value = bottoms[0]
        out["bottom_type"] = [value for _, _, value in bottoms]
        colors = _colors_before(text, start)
        if colors:
            out["bottom_color"] = sorted(colors)
    shoes = _find_nouns(text, SHOE_WORDS)
    if shoes:
        start, _, value = shoes[0]
        typed = [value for _, _, value in shoes if value]
        if typed:
            out["shoes"] = typed
        colors = _colors_before(text, start)
        if colors:
            out["shoe_color"] = sorted(colors)
    bags = _find_nouns(text, BAG_WORDS)
    if NO_BAG.search(text):
        out["bag"] = ["none"]
        out["bag_present"] = False
    elif bags:
        typed = [value for _, _, value in bags if value]
        out["bag"] = typed or None
        out["bag_present"] = True
    else:
        out["bag_present"] = False
    accessories = _find_nouns(text, ACCESSORY_WORDS)
    out["accessory"] = [value for _, _, value in accessories] or None
    out["accessory_present"] = bool(accessories)
    return out


def matches(spec_value: str, found) -> bool:
    if isinstance(found, list):
        return spec_value in found
    return spec_value == found


def agreement(pairs) -> dict:
    stats = defaultdict(lambda: {"applicable": 0, "mentioned": 0, "agree": 0})
    for spec, caption in pairs:
        found = extract(caption)
        for name in ATTRIBUTES:
            if spec[name] == "none" and name in ("hair_color", "bottom_type", "bottom_color"):
                continue
            cell = stats[name]
            cell["applicable"] += 1
            if name in ("bag", "accessory") and spec[name] == "none":
                value = found[name]
                cell["mentioned"] += 1
                cell["agree"] += value is None or value == ["none"]
                continue
            if found[name] is not None:
                cell["mentioned"] += 1
                cell["agree"] += matches(spec[name], found[name])
        for name, key in (("bag", "bag_present"), ("accessory", "accessory_present")):
            cell = stats[key]
            cell["applicable"] += 1
            cell["mentioned"] += 1
            cell["agree"] += found[key] == (spec[name] != "none")
    result = {}
    for name, cell in stats.items():
        result[name] = {
            **cell,
            "mention_rate": round(cell["mentioned"] / cell["applicable"], 4) if cell["applicable"] else None,
            "agree_when_mentioned": round(cell["agree"] / cell["mentioned"], 4) if cell["mentioned"] else None,
            "agree_overall": round(cell["agree"] / cell["applicable"], 4) if cell["applicable"] else None,
        }
    return result
