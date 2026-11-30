"""Turning a crop into a caption pair with a vision model served by Ollama.

Ollama speaks plain HTTP, so there is no SDK here — just urllib and a retry loop.
"""

from __future__ import annotations

import base64
import io
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

PROMPT_VERSION = "v4"
DEFAULT_MODEL = "gemma4:26b"
DEFAULT_HOST = "http://localhost:11434"

UPSCALE = 4  # crops are ~80x180; the vision encoder sees far more detail upscaled
MIN_WORDS = 13  # CUHK-PEDES's observed shortest caption; below this we retry
MAX_WORDS = 40

_SHARED = (
    "You are annotating a surveillance image for a person-search dataset. "
    "Write ONE description, as a single sentence or two short ones. "
    "It must be between 20 and 30 words -- count them before answering. "
    "If more than one person is visible, describe ONLY the largest, most central "
    "figure, and ignore everyone else. "
    "Describe only what you can clearly identify. If you cannot tell what an object "
    "is, or whether the person is carrying anything, leave it out rather than "
    "guessing -- an omission is correct, an invention is not. "
    "Scenery in front of the person -- foliage, bushes, vehicles, bins, railings, "
    "furniture -- is not part of them and is not something they carry. Call an item "
    "carried or held only if you can see it in a hand or on a shoulder. If part of "
    "the body is hidden behind something, say nothing about that part. "
    "To say which way the person faces, write \"seen from behind\", \"facing the "
    "viewer\" or \"in profile\" -- do not refer to a camera. Do not mention the image, "
    "the background, or that this is a rendering. "
    "Do not speculate about identity, occupation or mood. "
    "Reply with the description alone and nothing else."
)

#: The two personas. Their separation is the whole point: sampling one prompt twice
#: at high temperature returns near-identical text, so the diversity has to be built
#: into the instructions rather than into the sampler.
PERSONAS: dict[str, str] = {
    "garments": (
        _SHARED + " Focus on clothing: each garment, its colour, its sleeve or leg "
        "length, and footwear. Mention hair colour and length if visible."
    ),
    "bearing": (
        _SHARED + " Focus on the person's build, posture, which way they face or walk, "
        "what they carry or hold, and any bag, backpack or accessory. Mention clothing "
        "only briefly, to place the rest."
    ),
}


class CaptionError(RuntimeError):
    """The model did not return a usable caption."""


@dataclass(frozen=True, slots=True)
class Caption:
    persona: str
    text: str
    raw: str


def encode_crop(path: Path, *, upscale: int = UPSCALE) -> str:
    """Base64 JPEG of the crop, optionally enlarged with a high-quality filter."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        if upscale > 1:
            image = image.resize(
                (image.width * upscale, image.height * upscale), Image.LANCZOS
            )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode()


def _clean(text: str) -> str:
    text = text.strip()
    # Models sometimes wrap the answer in quotes or lead with a label.
    for prefix in ("Description:", "Caption:", "Answer:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    return text.strip('"').strip().replace("\n", " ")


def _validate(text: str) -> str:
    words = len(text.split())
    if words < MIN_WORDS:
        raise CaptionError(f"caption too short ({words} words): {text!r}")
    if words > MAX_WORDS:
        raise CaptionError(f"caption too long ({words} words): {text!r}")
    return text


class Captioner:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        upscale: int = UPSCALE,
        think: bool = False,
        temperature: float = 0.8,
        timeout: float = 120.0,
        attempts: int = 3,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.upscale = upscale
        self.think = think
        self.temperature = temperature
        self.timeout = timeout
        self.attempts = attempts

    def _generate(self, prompt: str, image_b64: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "think": self.think,
            "options": {"temperature": self.temperature},
        }
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())["response"]

    def caption(self, image_path: Path, persona: str) -> Caption:
        """One caption, retried on transport failure or an unusable answer."""
        image_b64 = encode_crop(image_path, upscale=self.upscale)
        prompt = PERSONAS[persona]
        last: Exception | None = None
        for attempt in range(self.attempts):
            if attempt:
                time.sleep(2**attempt + random.random())
            try:
                raw = self._generate(prompt, image_b64)
                return Caption(persona=persona, text=_validate(_clean(raw)), raw=raw)
            except (urllib.error.URLError, OSError, KeyError, CaptionError) as error:
                last = error
        raise CaptionError(f"{image_path.name}/{persona} failed after {self.attempts} attempts: {last}")

    def caption_pair(self, image_path: Path) -> list[Caption]:
        """The two captions of a crop, one per persona, in a fixed order."""
        return [self.caption(image_path, persona) for persona in PERSONAS]
