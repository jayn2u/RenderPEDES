from __future__ import annotations

import hashlib
import io
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path, PurePath

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import gaussian_blur, to_pil_image

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
DEGRADE_HEIGHT_MIN = 64
DEGRADE_HEIGHT_MAX = 192
DEGRADE_RESAMPLERS = ("bilinear", "bicubic", "box")
DEGRADE_BLUR_P = 0.3
DEGRADE_BLUR_SIGMA = (0.2, 1.2)
DEGRADE_JPEG_P = 0.5
DEGRADE_JPEG_QUALITY = (30, 90)
P13_SENSITIVITY_SEED = 13
REAL_PATH_MARKERS = ("cuhk-pedes", "cuhk_pedes", "icfg-pedes", "icfg_pedes", "rstpreid", "lab_datasets")
REAL_TEST_DATASETS = ("cuhk-pedes", "icfg-pedes", "rstpreid")
_RESAMPLER = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC, "box": Image.Resampling.BOX}


@dataclass(frozen=True)
class Split:
    images: list[str]
    image_pids: list[int]
    captions: list[str]
    caption_pids: list[int]
    caption_images: list[int]


BENCHMARKS = {
    "cuhk-pedes": ("CUHK-PEDES", "reid_raw.json", "file_path", ("train", "val", "test")),
    "icfg-pedes": ("ICFG-PEDES", "ICFG-PEDES.json", "file_path", ("train", "test")),
    "rstpreid": ("RSTPReid", "data_captions.json", "img_path", ("train", "val", "test")),
}


def resolve_dataset(dataset: str, data_root: Path, annotations: Path, image_root: Path):
    if dataset == "custom":
        return Path(annotations), Path(image_root), None
    directory, filename, image_key, _ = BENCHMARKS[dataset]
    root = Path(data_root) / directory
    return root / filename, root / "imgs", image_key


def load_split(annotations: Path, split: str, image_key: str | None = None, limit: int | None = None, *, ids=None, image_root: Path | None = None) -> Split:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    records = [r for r in json.loads(Path(annotations).read_text()) if r["split"] == split]
    if ids is not None:
        keep = set(ids)
        records = [r for r in records if r["id"] in keep]
    if limit is not None:
        records = records[:limit]
    images, image_pids, captions, caption_pids, caption_images = [], [], [], [], []
    for index, record in enumerate(records):
        key = image_key or ("file_path" if "file_path" in record else "img_path")
        images.append(record[key])
        image_pids.append(int(record["id"]))
        for caption in record["captions"]:
            captions.append(caption)
            caption_pids.append(int(record["id"]))
            caption_images.append(index)
    if image_root is not None:
        for image in images:
            check_image_path(image_root, image)
    return Split(images, image_pids, captions, caption_pids, caption_images)


class Letterbox:
    def __init__(self, size: tuple[int, int]):
        self.size = size

    def __call__(self, image):
        height, width = self.size
        image = image.convert("RGB")
        scale = min(height / image.height, width / image.width)
        new_width = min(width, max(1, round(image.width * scale)))
        new_height = min(height, max(1, round(image.height * scale)))
        resized = image.resize((new_width, new_height), Image.BICUBIC)
        canvas = Image.new("RGB", (width, height), (0, 0, 0))
        canvas.paste(resized, ((width - new_width) // 2, (height - new_height) // 2))
        return canvas


def validate_nam_threshold(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("nam_threshold must be a real number in (0, 1)")
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise ValueError("nam_threshold must be a real number in (0, 1)")
    return number


def validate_degrade_p(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("degrade_p must be a real number in [0, 1]")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("degrade_p must be a real number in [0, 1]")
    return number


def degrade_spec():
    return {
        "height_min": DEGRADE_HEIGHT_MIN,
        "height_max": DEGRADE_HEIGHT_MAX,
        "resamplers": list(DEGRADE_RESAMPLERS),
        "blur_p": DEGRADE_BLUR_P,
        "blur_sigma": list(DEGRADE_BLUR_SIGMA),
        "jpeg_p": DEGRADE_JPEG_P,
        "jpeg_quality": list(DEGRADE_JPEG_QUALITY),
        "kernel": "odd int(ceil(6*sigma))",
        "order": ["resize", "blur", "jpeg"],
        "package": "one treatment arm",
    }


def assert_synthetic_location(*parts):
    for part in parts:
        text = str(part).lower()
        for marker in REAL_PATH_MARKERS:
            if marker in text:
                raise ValueError(f"P13 refuses real data: {part}")


def _blur_kernel(sigma):
    return int(math.ceil(6 * sigma)) | 1


def _apply_package(image, rng):
    height = rng.randint(DEGRADE_HEIGHT_MIN, DEGRADE_HEIGHT_MAX)
    resample = _RESAMPLER[rng.choice(DEGRADE_RESAMPLERS)]
    width = max(1, int(round(image.width * (height / image.height))))
    image = image.resize((width, height), resample)
    if rng.random() < DEGRADE_BLUR_P:
        sigma = rng.uniform(*DEGRADE_BLUR_SIGMA)
        kernel = _blur_kernel(sigma)
        blurred = gaussian_blur(image, kernel_size=[kernel, kernel], sigma=[sigma, sigma])
        image = blurred if isinstance(blurred, Image.Image) else to_pil_image(blurred)
    if rng.random() < DEGRADE_JPEG_P:
        quality = rng.randint(*DEGRADE_JPEG_QUALITY)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")
    return image


def _sample_rng(seed, sample_key):
    if not sample_key:
        raise ValueError("sample mode requires a sample key")
    assert_synthetic_location(sample_key)
    digest = hashlib.sha256(f"{seed}\n{sample_key}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


class DegradeThen:
    accepts_sample_key = True

    def __init__(self, base, p, seed, mode, worker_id):
        self.base = base
        self.p = p
        self.seed = int(seed)
        self.mode = mode
        self.worker_id = worker_id
        self.epoch = 0
        self._streams = {}
        self.transforms = getattr(base, "transforms", [])

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self._streams = {}

    def _rng(self, sample_key):
        if self.mode == "sample":
            return _sample_rng(self.seed, sample_key)
        if self.mode != "worker":
            raise ValueError("degrade mode must be worker or sample")
        worker_id = self.worker_id
        if worker_id is None:
            info = torch.utils.data.get_worker_info()
            worker_id = 0 if info is None else info.id
        key = (worker_id, self.epoch)
        rng = self._streams.get(key)
        if rng is None:
            digest = hashlib.sha256(f"{self.seed}\nworker:{worker_id}\nepoch:{self.epoch}".encode()).digest()
            rng = random.Random(int.from_bytes(digest[:8], "big"))
            self._streams[key] = rng
        return rng

    def __call__(self, image, sample_key=None):
        if self.p > 0.0:
            rng = self._rng(sample_key)
            if rng.random() < self.p:
                image = _apply_package(image, rng)
        return self.base(image)


def image_transform(size: tuple[int, int], train: bool = False, augmentation: str = "basic", input_mode: str = "squash", degrade_p: float = 0.0, seed: int = 0, degrade_mode: str = "worker", worker_id=None):
    if augmentation not in ("basic", "erase", "color_erase"):
        raise ValueError(f"Unknown augmentation: {augmentation}")
    if input_mode not in ("squash", "letterbox"):
        raise ValueError(f"Unknown input mode: {input_mode}")
    degrade_p = validate_degrade_p(degrade_p)
    if input_mode == "letterbox":
        steps = [Letterbox(size)]
    else:
        steps = [transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC)]
    if train:
        steps += [transforms.RandomHorizontalFlip()]
        if augmentation == "color_erase":
            steps += [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)]
        steps += [transforms.Pad(10), transforms.RandomCrop(size)]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if train and augmentation != "basic":
        steps += [transforms.RandomErasing(p=0.5)]
    base = transforms.Compose(steps)
    if degrade_p == 0.0:
        return base
    return DegradeThen(base, degrade_p, seed, degrade_mode, worker_id)


def check_image_path(root: Path, path: str) -> Path:
    relative = PurePath(path)
    if relative.is_absolute() or relative.drive or relative.root:
        raise ValueError(f"Image path must be relative to the image root: {path}")
    if ".." in relative.parts or "__pycache__" in relative.parts or not relative.parts:
        raise ValueError(f"Image path escapes the image root {root}: {path}")
    return Path(root) / relative


def _open(root: Path, path: str):
    return Image.open(check_image_path(root, path)).convert("RGB")


class EpochCaptionDataset(Dataset):
    def __init__(self, split: Split, root: Path, transform, tokenizer, seed: int):
        groups: dict[int, list[int]] = {}
        for index, image in enumerate(split.caption_images):
            groups.setdefault(image, []).append(index)
        self.order = sorted(groups)
        if self.order != list(range(len(split.images))):
            raise ValueError("epoch caption sampling requires at least one caption on every image")
        self.groups = groups
        self.split, self.root, self.transform, self.tokenizer = split, Path(root), transform, tokenizer
        self.seed = int(seed)
        self.choice: list[int] | None = None

    def set_epoch(self, epoch: int):
        chosen = []
        for image in self.order:
            options = self.groups[image]
            path = self.split.images[image]
            digest = hashlib.sha256(f"C7-CAP-SAMPLE|{self.seed}|{int(epoch)}|{path}".encode()).digest()
            chosen.append(options[int.from_bytes(digest[:8], "big") % len(options)])
        self.choice = chosen

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        if self.choice is None:
            raise RuntimeError("epoch caption sampling requires set_epoch before reads")
        caption_index = self.choice[index]
        image = self.split.caption_images[caption_index]
        pixels = self.transform(_open(self.root, self.split.images[image]))
        tokens = self.tokenizer([self.split.captions[caption_index]])[0]
        return pixels, tokens, torch.tensor(self.split.caption_pids[caption_index])


class PairDataset(Dataset):
    def __init__(self, split: Split, root: Path, transform, tokenizer):
        self.split, self.root, self.transform, self.tokenizer = split, Path(root), transform, tokenizer

    def __len__(self):
        return len(self.split.captions)

    def __getitem__(self, index):
        image = self.split.caption_images[index]
        pixels = self.transform(_open(self.root, self.split.images[image]))
        tokens = self.tokenizer([self.split.captions[index]])[0]
        return pixels, tokens, torch.tensor(self.split.caption_pids[index])


class ImageDataset(Dataset):
    def __init__(self, split: Split, root: Path, transform):
        self.split, self.root, self.transform = split, Path(root), transform

    def __len__(self):
        return len(self.split.images)

    def __getitem__(self, index):
        return self.transform(_open(self.root, self.split.images[index]))


class SampleKeyedImageDataset(ImageDataset):
    def __getitem__(self, index):
        path = self.split.images[index]
        assert_synthetic_location(path)
        return self.transform(_open(self.root, path), sample_key=path)
