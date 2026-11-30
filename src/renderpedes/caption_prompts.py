from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields

EXTENSION_FIELDS = ("require_mentions", "pose_off_words", "build_age_words", "age_adjective_p", "omit_fields", "length_tolerance",
                    "corrective_retry", "pattern_rule", "pose_phrases", "reject_negated_absence", "caption_retries", "length_by_content",
                    "length_margin")


@dataclass(frozen=True)
class PromptSpec:
    version: str
    extract_prompt: str
    caption_prompt: str
    styles: dict[str, str]
    lengths: tuple[str, ...]
    length_bounds: dict[str, tuple[int, int]]
    include_pose_p: float = 1.0
    pose_styles: tuple[str, ...] = ()
    style_weights: dict[str, float] = field(default_factory=dict)
    pose_on: str = ""
    pose_off: str = ""
    unclear_gender_rule: str = ""
    extract_temperature: float = 0.2
    caption_temperature: float = 0.9
    require_mentions: tuple[str, ...] = ()
    pose_off_words: tuple[str, ...] = ()
    build_age_words: tuple[str, ...] = ()
    age_adjective_p: float = 0.5
    omit_fields: tuple[str, ...] = ()
    length_tolerance: float = 0.0
    corrective_retry: bool = False
    pattern_rule: str = ""
    pose_phrases: tuple[tuple[str, str], ...] = ()
    reject_negated_absence: bool = False
    caption_retries: int | None = None
    length_by_content: bool = False
    length_margin: int = 0

    def weight(self, style: str) -> float:
        return self.style_weights.get(style, 1.0)

    def digest(self) -> str:
        defaults = {item.name: item.default for item in fields(self) if item.name in EXTENSION_FIELDS}
        data = {key: value for key, value in asdict(self).items() if key not in defaults or value != defaults[key]}
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def tolerance_bounds(lengths: tuple[str, ...], tolerance: float) -> dict[str, tuple[int, int]]:
    bounds = {}
    for length in lengths:
        low, high = (int(value) for value in re.match(r"(\d+)-(\d+)", length).groups())
        bounds[length] = (round(low * (1 - tolerance)), round(high * (1 + tolerance)))
    return bounds


def nominal_bounds(lengths: tuple[str, ...]) -> dict[str, tuple[int, int]]:
    return {length: tuple(int(value) for value in re.match(r"(\d+)-(\d+)", length).groups()) for length in lengths}


V5 = PromptSpec(
    version="v5",
    extract_prompt=(
        "Look at the largest, most central person in this surveillance crop and fill in this JSON. "
        "Use \"unclear\" for any field that has truly no visual cue. "
        "{\"gender\": \"man|woman|unclear\", \"gender_cues\": \"short reason\", "
        "\"age_group\": \"young|middle-aged|elderly|unclear\", \"hair\": \"colour and length\", "
        "\"upper\": \"garment, colour, sleeve length, pattern\", \"lower\": \"garment, colour, length, pattern\", "
        "\"shoes\": \"type and colour\", \"carried\": [\"only if visibly held or worn\"], "
        "\"accessories\": [\"hat, glasses, belt, watch, scarf ... if visible\"], "
        "\"orientation\": \"front|back|left|right|unclear\", \"build\": \"slim|medium|heavy|unclear\"} "
        "Judge apparent gender from body shape, hair, and clothing; it is expected, not speculation. "
        "Name the actual colour of the hair, upper garment, lower garment, and shoes, and list every item the person "
        "visibly carries. Never invent objects hidden behind scenery."
    ),
    caption_prompt=(
        "Write one {LENGTH} description of this person, using the attributes below as ground truth and the image "
        "for detail. Attributes: {ATTRIBUTES} Style: {STYLE} Refer to the person as \"{SUBJECT}\". {RULES}"
        "Do not mention the image, camera, background, or rendering. Reply with the description only."
    ),
    styles={
        "head_to_toe": "Go from head to toe: hair, upper garment, lower garment, shoes, then anything carried.",
        "salient_first": "Open with the single most eye-catching garment or colour, then fill in the rest of the outfit.",
        "carried_first": "Open with what the person carries and any accessories, then describe the clothing.",
        "motion_first": "Open with the person's posture or the direction they are walking or facing, then describe the clothing.",
        "two_sentences": "Write exactly two short sentences: the first about the upper body, the second about the lower body and shoes.",
        "single_sentence": "Write a single flowing sentence, joining the details with commas and \"and\".",
        "build_and_hair_first": "Open with the person's build and hair, then describe the outfit.",
        "toe_to_head": "Work upward: shoes first, then the lower garment, the upper garment, and finally the hair.",
        "colour_led": "Lead with colours: name the outfit's main colours first and then say which garment each belongs to.",
        "plain_inventory": "Describe the person plainly and neutrally, listing the visible clothing and items without embellishment.",
    },
    lengths=("15-25 word", "25-40 word", "40-60 word"),
    length_bounds={"15-25 word": (10, 35), "25-40 word": (17, 55), "40-60 word": (28, 80)},
    include_pose_p=1.0,
    pose_styles=("motion_first",),
    style_weights={"motion_first": 0.5},
    pose_on="",
    pose_off="Do not describe the person's posture, walking direction, or which way they face. ",
    unclear_gender_rule="Do not state or imply the person's gender; use \"they\" if you need a pronoun. ",
)

V6_PATTERN_RULE = (
    "Follow this sentence pattern in order. Replace each bracketed slot with the matching attribute in a short "
    "natural phrase; you may expand a slot with detail from the image to reach the length, as long as you add no "
    "garment, colour, or object that is not listed: "
)

V6_PLAIN_PATTERNS = (
    '[SUBJECT] has [HAIR] and wears [UPPER] with [LOWER]. [PRONOUN] has on [SHOES] and carries [CARRIED].',
    '[SUBJECT] in [UPPER] and [LOWER], with [HAIR], [SHOES] and [CARRIED].',
    '[SUBJECT] dons [UPPER], [LOWER] and [SHOES], has [HAIR] and carries [CARRIED].',
    '[SUBJECT] with [HAIR] is dressed in [UPPER], [LOWER] and [SHOES]; [PRONOUN] carries [CARRIED].',
    'Carrying [CARRIED], [SUBJECT] wears [UPPER], [LOWER] and [SHOES], and has [HAIR].',
    '[SHOES], [LOWER] and [UPPER] dress [SUBJECT]. [PRONOUN] has [HAIR] and [CARRIED].',
    '[UPPER] and [LOWER] make up the outfit of [SUBJECT], who has [HAIR], wears [SHOES] and carries [CARRIED].',
    '[SUBJECT]: [HAIR], [UPPER], [LOWER], [SHOES], [CARRIED].',
    'This is [SUBJECT] with [HAIR], dressed in [UPPER] and [LOWER], wearing [SHOES] and carrying [CARRIED].',
    '[SUBJECT] is in [UPPER]. Below it [PRONOUN] wears [LOWER] and [SHOES]. [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [CARRIED] and is dressed in [UPPER], [LOWER] and [SHOES]; [PRONOUN] has [HAIR].',
    'Look for [SUBJECT] with [HAIR], [UPPER], [LOWER], [SHOES] and [CARRIED].',
    '[SUBJECT] dressed in [UPPER] over [LOWER], paired with [SHOES]. [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT], whose face is framed by [HAIR], wears [UPPER], [LOWER] and [SHOES] and carries [CARRIED].',
    '[SUBJECT] sports [UPPER] and [LOWER], finished with [SHOES]. [PRONOUN] has [HAIR] and has [CARRIED].',
    'On top [SUBJECT] wears [UPPER]; below, [LOWER] and [SHOES]. [PRONOUN] has [HAIR] and [CARRIED].',
    '[SUBJECT] with [CARRIED] wears [UPPER], [LOWER] and [SHOES] and has [HAIR].',
    '[SUBJECT] has [HAIR]. [PRONOUN] wears [UPPER], [LOWER] and [SHOES], and [PRONOUN] carries [CARRIED].',
    '[SUBJECT] with [HAIR] is dressed in [UPPER] and [LOWER], and has [SHOES] and [CARRIED].',
    'Starting at the bottom, [SUBJECT] wears [SHOES], [LOWER] and [UPPER]; [PRONOUN] has [HAIR] and carries [CARRIED].',
    'The outfit of [SUBJECT] is [UPPER], [LOWER] and [SHOES]; [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] keeps [CARRIED] and wears [UPPER] with [LOWER] and [SHOES]. [PRONOUN] has [HAIR].',
    '[SUBJECT] has on [UPPER], [LOWER] and [SHOES], with [HAIR] and [CARRIED].',
    'With [HAIR], [SUBJECT] wears [UPPER] and [LOWER], along with [SHOES], and carries [CARRIED].',
    '[SUBJECT] is clad in [UPPER] and [LOWER], wears [SHOES], has [HAIR] and carries [CARRIED].',
    '[SUBJECT] wearing [UPPER], [LOWER], [SHOES]. [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [HAIR], [UPPER], [LOWER] and [SHOES], and [PRONOUN] carries [CARRIED].',
    '[UPPER] and [LOWER] are worn by [SUBJECT], who has [HAIR], [SHOES] and [CARRIED].',
    '[SUBJECT] carries [CARRIED]. [PRONOUN] wears [UPPER], [LOWER] and [SHOES], and has [HAIR].',
    '[SUBJECT] has [HAIR] and has [UPPER] on. [PRONOUN] also wears [LOWER] with [SHOES] and carries [CARRIED].',
    '[SHOES], [LOWER] and [UPPER] are what [SUBJECT] wears; [PRONOUN] has [HAIR] and [CARRIED].',
    '[SUBJECT] is out in [UPPER] and [LOWER] with [SHOES], has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [HAIR] and dresses in [UPPER] and [LOWER]. [PRONOUN] wears [SHOES]. [PRONOUN] carries [CARRIED].',
    '[SUBJECT], [HAIR], wears [UPPER], [LOWER] and [SHOES] and carries [CARRIED].',
    'Here is [SUBJECT] in [UPPER], [LOWER] and [SHOES], with [HAIR] and [CARRIED].',
    '[SUBJECT] chose [UPPER] and [LOWER] with [SHOES]; [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has a look completed by [UPPER], [LOWER] and [SHOES], with [HAIR]; [PRONOUN] carries [CARRIED].',
    '[SUBJECT] is in [SHOES], [LOWER] and [UPPER], has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [UPPER] and [LOWER] on. [PRONOUN] has [HAIR], [SHOES] and [CARRIED].',
    '[SUBJECT] who has [HAIR] wears [UPPER], [LOWER] and [SHOES] and carries [CARRIED].',
    '[SUBJECT] has [CARRIED], [HAIR], [UPPER], [LOWER] and [SHOES].',
    '[SUBJECT] can be recognised by [UPPER], [LOWER], [SHOES], [HAIR] and [CARRIED].',
    'The most noticeable thing about [SUBJECT] is [UPPER]; [PRONOUN] also wears [LOWER] and [SHOES], has [HAIR] and carries [CARRIED].',
    '[SUBJECT] pairs [UPPER] with [LOWER] and [SHOES]. [PRONOUN] has [HAIR]. [PRONOUN] carries [CARRIED].',
    '[SUBJECT] has [HAIR] and [CARRIED], and is dressed in [UPPER], [LOWER] and [SHOES].',
    '[SUBJECT] has [UPPER] on top, [LOWER] below and [SHOES] on the feet; [PRONOUN] also has [HAIR] and carries [CARRIED].',
    '[SUBJECT] with [HAIR] and [CARRIED] has [UPPER], [LOWER] and [SHOES] on.',
    "[SUBJECT]'s outfit: [UPPER], [LOWER] and [SHOES]. [PRONOUN] has [HAIR] and carries [CARRIED].",
    '[SUBJECT] has [HAIR]; [PRONOUN] wears [UPPER] and [LOWER], steps out in [SHOES] and carries [CARRIED].',
    'From head to toe, [SUBJECT] has [HAIR], [UPPER], [LOWER] and [SHOES], and carries [CARRIED].',
    'From the feet up, [SUBJECT] wears [SHOES], [LOWER] and [UPPER], has [HAIR] and carries [CARRIED].',
    '[SUBJECT] carrying [CARRIED] has [HAIR] and wears [UPPER] with [LOWER] and [SHOES].',
    'A combination of [UPPER] and [LOWER] with [SHOES] is what [SUBJECT] has on; [PRONOUN] has [HAIR] and [CARRIED].',
    '[SUBJECT]: the top is [UPPER], the bottom is [LOWER], the shoes are [SHOES], and [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [UPPER] and [LOWER] on, wears [SHOES], has [HAIR] and is carrying [CARRIED].',
    '[SUBJECT] has [HAIR] and wears [SHOES]. [PRONOUN] is in [UPPER] and [LOWER] and carries [CARRIED].',
    'Notice [SUBJECT] with [HAIR], wearing [UPPER], [LOWER] and [SHOES] and carrying [CARRIED].',
    '[SUBJECT] is dressed in [UPPER] with [LOWER] and has [SHOES], [HAIR] and [CARRIED].',
    '[SUBJECT] has [CARRIED] and wears [SHOES], [LOWER] and [UPPER]; [PRONOUN] has [HAIR].',
    '[SUBJECT] is dressed in [UPPER] and [LOWER], with [SHOES] and [HAIR], carrying [CARRIED].',
    '[SUBJECT]. [HAIR]. [UPPER], [LOWER], [SHOES]. [CARRIED].',
    'There is [SUBJECT] in [UPPER] and [LOWER], who has [SHOES], [HAIR] and [CARRIED].',
    '[SUBJECT] is in [UPPER], [LOWER] and [SHOES] and has [HAIR] and [CARRIED].',
    '[SUBJECT] has [HAIR] and [UPPER]; [PRONOUN] also has [LOWER], [SHOES] and [CARRIED].',
    '[SUBJECT] has [UPPER], [LOWER] and [SHOES], and finishes the look with [HAIR] and [CARRIED].',
    'For [SUBJECT] it is [UPPER] on top; [LOWER] and [SHOES] complete the outfit. [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [HAIR], is in [UPPER] and [LOWER], wears [SHOES] and carries [CARRIED].',
    '[CARRIED], [UPPER], [LOWER] and [SHOES] describe [SUBJECT], who has [HAIR].',
    '[SUBJECT] is clad in [UPPER] matched with [LOWER] and [SHOES], and has [HAIR] and [CARRIED].',
    '[SUBJECT] with [HAIR] wears [UPPER]. [PRONOUN] has [LOWER] and [SHOES] and carries [CARRIED].',
    '[SUBJECT] is in [UPPER] with [LOWER]; [PRONOUN] has [SHOES], [HAIR] and [CARRIED].',
    'There is [SUBJECT] with [HAIR] who wears [UPPER], [LOWER] and [SHOES] and carries [CARRIED].',
    '[SUBJECT] has [HAIR] and wears [UPPER], [LOWER] and [SHOES], carrying [CARRIED].',
    'The colours on [SUBJECT] come from [UPPER], [LOWER] and [SHOES]; [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [SHOES], [LOWER], [UPPER] and [HAIR], and carries [CARRIED].',
    '[SUBJECT] has [UPPER] and [LOWER] with [SHOES]. [PRONOUN] carries [CARRIED]. [PRONOUN] has [HAIR].',
    '[SUBJECT] dresses in [UPPER] and [LOWER], and has [SHOES], [HAIR] and [CARRIED].',
    'Under [HAIR], [SUBJECT] has [UPPER] and [LOWER]; [PRONOUN] also has [SHOES] and [CARRIED].',
    '[SUBJECT] is dressed in [SHOES], [LOWER] and [UPPER], and has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [HAIR]. [PRONOUN] carries [CARRIED]. [PRONOUN] wears [UPPER], [LOWER] and [SHOES].',
    '[SUBJECT] is easy to spot in [UPPER] and [LOWER], with [SHOES], [HAIR] and [CARRIED].',
    '[SUBJECT] has on [SHOES] and [LOWER] with [UPPER] above, along with [HAIR] and [CARRIED].',
    '[SUBJECT] with [HAIR] wears [UPPER], [LOWER] and [SHOES] while carrying [CARRIED].',
    '[SUBJECT] is in [UPPER], [LOWER] and [SHOES]; [PRONOUN] has [HAIR] and carries [CARRIED].',
)

V6_POSE_PATTERNS = (
    '[SUBJECT] [POSE], wearing [UPPER], [LOWER] and [SHOES], with [HAIR] and [CARRIED].',
    '[SUBJECT] with [HAIR] [POSE]. [PRONOUN] wears [UPPER], [LOWER] and [SHOES] and carries [CARRIED].',
    'With [UPPER] and [LOWER] over [SHOES], [SUBJECT] [POSE]; [PRONOUN] has [HAIR] and carries [CARRIED].',
    'In [UPPER], [LOWER] and [SHOES], [SUBJECT] [POSE]; [PRONOUN] has [HAIR] and [CARRIED].',
    '[SUBJECT] has [HAIR] and [CARRIED] and [POSE] in [UPPER], [LOWER] and [SHOES].',
    '[SUBJECT] [POSE]. [PRONOUN] has [HAIR], [UPPER], [LOWER], [SHOES] and [CARRIED].',
    'Dressed in [UPPER] and [LOWER], [SUBJECT] [POSE] in [SHOES], with [HAIR] and [CARRIED].',
    '[SUBJECT] carrying [CARRIED] [POSE]; [PRONOUN] has [HAIR] and wears [UPPER], [LOWER] and [SHOES].',
    '[SUBJECT] is in [UPPER] and [LOWER] with [SHOES] and [POSE]. [PRONOUN] has [HAIR] and carries [CARRIED].',
    '[SUBJECT] has [HAIR], wears [UPPER], [LOWER] and [SHOES], carries [CARRIED] and [POSE].',
    '[SUBJECT] with [CARRIED] [POSE], dressed in [UPPER], [LOWER] and [SHOES], with [HAIR].',
    'In [UPPER], [LOWER] and [SHOES], [SUBJECT] with [HAIR] [POSE] and carries [CARRIED].',
    '[SUBJECT] has [HAIR], [UPPER], [LOWER], [SHOES] and [CARRIED], and [POSE].',
    'Feet in [SHOES], legs in [LOWER], torso in [UPPER]: [SUBJECT] has [HAIR], carries [CARRIED] and [POSE].',
    '[SUBJECT] with [HAIR] wears [UPPER] and [LOWER]. [PRONOUN] [POSE] in [SHOES] and carries [CARRIED].',
    '[SUBJECT], who [POSE], wears [UPPER], [LOWER] and [SHOES] and has [HAIR] and [CARRIED].',
    '[SUBJECT] in [UPPER] and [LOWER] [POSE]. [PRONOUN] has [SHOES], [HAIR] and [CARRIED].',
    '[SUBJECT] has [HAIR]. [PRONOUN] [POSE], dressed in [UPPER], [LOWER] and [SHOES], carrying [CARRIED].',
    '[SUBJECT] in [UPPER] [POSE]; [PRONOUN] also wears [LOWER] and [SHOES], has [HAIR] and carries [CARRIED].',
    '[SUBJECT] with [CARRIED] and [HAIR] [POSE], wearing [UPPER], [LOWER] and [SHOES].',
    '[SUBJECT] is dressed in [UPPER], [LOWER] and [SHOES]. [PRONOUN] has [HAIR], carries [CARRIED] and [POSE].',
    '[SUBJECT] wearing [SHOES], [LOWER] and [UPPER] [POSE]; [PRONOUN] has [HAIR] and [CARRIED].',
    'Here [SUBJECT] has on [UPPER] with [LOWER] and [SHOES]. [PRONOUN] [POSE]. [PRONOUN] has [HAIR] and carries [CARRIED].',
    'Carrying [CARRIED], [SUBJECT] has [HAIR], wears [UPPER], [LOWER] and [SHOES], and [POSE].',
    '[SUBJECT] has [HAIR] and [POSE] in [UPPER], [LOWER] and [SHOES], carrying [CARRIED].',
    '[SUBJECT], [HAIR], [POSE] in [UPPER], [LOWER] and [SHOES] with [CARRIED].',
    'The outfit of [SUBJECT] is [UPPER], [LOWER] and [SHOES]; [PRONOUN] has [HAIR] and [CARRIED] and [POSE].',
    'Seen in [UPPER], [LOWER] and [SHOES], [SUBJECT] has [HAIR] and [CARRIED], and [POSE].',
    'With [HAIR], [SUBJECT] in [UPPER] and [LOWER] [POSE], with [SHOES] and [CARRIED].',
    '[SUBJECT] carries [CARRIED] and [POSE]. [PRONOUN] has [HAIR] and wears [UPPER], [LOWER] and [SHOES].',
)

V6_POSE_OFF_WORDS = (
    "facing", "faces", "walking", "walks", "standing", "stands", "profile", "behind", "viewer", "front", "back",
    "side", "sideways", "left", "right", "towards", "toward", "away", "posture", "striding", "running", "sitting",
    "riding", "turned",
)
V6_BUILD_AGE_WORDS = (
    "slim", "thin", "slender", "medium", "build", "heavy", "heavyset", "stocky", "chubby", "fat", "overweight",
    "muscular", "young", "old", "older", "elderly", "adult", "teenager", "teen", "middle", "aged", "age", "child", "kid",
    "twenties", "thirties", "forties", "fifties",
)

V6_LENGTHS = ("15-25 word", "25-35 word", "35-45 word")
V6_LENGTH_TOLERANCE = 0.2
V6_POSE_PHRASES = (("front", "faces forward"), ("back", "is seen from behind"), ("left", "faces left"), ("right", "faces right"))

V6 = PromptSpec(
    version="v6",
    extract_prompt=(
        "Look at the largest, most central person in this crop and fill in this JSON. "
        "Use \"unclear\" only for a field with no visual cue at all, and an empty list when nothing is there. "
        "{\"gender\": \"man|woman|unclear\", \"gender_cues\": \"short reason\", "
        "\"age_group\": \"young|middle-aged|elderly|unclear\", "
        "\"hair\": \"colour, length and style, e.g. short black, long brown ponytail, bald, hidden under a cap\", "
        "\"upper\": \"garment, colour, sleeve length, pattern\", \"lower\": \"garment, colour, length, pattern\", "
        "\"shoes\": \"type and colour, e.g. white sneakers, black boots\", "
        "\"carried\": [\"bags, backpacks or objects visibly held or worn on the body\"], "
        "\"accessories\": [\"hat, cap, glasses, belt, watch, scarf, mask ... only if visible\"], "
        "\"orientation\": \"front|back|left|right|unclear\", \"build\": \"slim|medium|heavy|unclear\"} "
        "Read apparent gender from body shape, hair, and clothing, and give your best reading whenever there is a cue. "
        "Name the actual colour of the hair, upper garment, lower garment, and shoes. Check the feet for shoes and the "
        "hands, shoulders and back for bags. Never invent objects hidden behind scenery."
    ),
    caption_prompt=(
        "Write one {LENGTH} description of this person, using the attributes below as the facts and the image for "
        "detail. Attributes: {ATTRIBUTES} Style: {STYLE} [SUBJECT] stands for \"{SUBJECT}\" and [PRONOUN] for the "
        "matching pronoun. {RULES}Mention the hair, the shoes, and every carried item and accessory that is listed, "
        "and add no garment, colour, or object that is not listed. Call hair length short, long, shoulder-length, or "
        "medium-length, and say nothing about body build or age beyond the words given for the person. "
        "Do not say what the person does not have or carry. "
        "Do not mention the image, camera, background, or rendering. Reply with the description only."
    ),
    styles={
        **{f"plain_{index:03d}": V6_PATTERN_RULE + text for index, text in enumerate(V6_PLAIN_PATTERNS, 1)},
        **{f"pose_{index:03d}": V6_PATTERN_RULE + text for index, text in enumerate(V6_POSE_PATTERNS, 1)},
    },
    lengths=V6_LENGTHS,
    length_bounds=tolerance_bounds(V6_LENGTHS, V6_LENGTH_TOLERANCE),
    include_pose_p=0.3,
    pose_styles=tuple(f"pose_{index:03d}" for index in range(1, len(V6_POSE_PATTERNS) + 1)),
    pose_on="",
    pose_off=(
        "Do not say which way the person faces or moves, and avoid the words walking, standing, front, back, side, "
        "left, right, behind, and profile; name a backpack without saying where it sits, and do not say which hand "
        "holds something. "
    ),
    unclear_gender_rule="Do not state or imply the person's gender; use \"they\" if you need a pronoun. ",
    require_mentions=("gender", "hair", "shoes", "carried", "accessories"),
    pose_off_words=V6_POSE_OFF_WORDS,
    build_age_words=V6_BUILD_AGE_WORDS,
    age_adjective_p=0.1,
    omit_fields=("build", "age_group"),
    length_tolerance=V6_LENGTH_TOLERANCE,
    corrective_retry=True,
    pattern_rule=V6_PATTERN_RULE,
    pose_phrases=V6_POSE_PHRASES,
    reject_negated_absence=True,
    caption_retries=1,
    length_by_content=True,
    length_margin=2,
)

SPECS: dict[str, PromptSpec] = {V5.version: V5, V6.version: V6}


def get_spec(version: str) -> PromptSpec:
    try:
        return SPECS[version]
    except KeyError:
        raise KeyError(f"unknown prompt version {version!r}; known: {sorted(SPECS)}") from None
