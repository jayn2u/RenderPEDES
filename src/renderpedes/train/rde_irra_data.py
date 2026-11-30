from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .data import BENCHMARKS, MEAN, STD, Split, check_image_path, load_split, resolve_dataset


def synthetic_training_split(config):
    split = load_split(config.annotations, "train", limit=config.train_limit, image_root=config.image_root)
    ids = sorted(set(split.image_pids))
    if config.train_id_fraction != 1.0:
        ids = sorted(random.Random(config.train_id_seed).sample(ids, round(config.train_id_fraction * len(ids))))
        if not ids:
            raise ValueError("train_id_fraction keeps zero training identities")
    if config.persona == "both" and config.train_id_fraction == 1.0:
        return split
    keep = set(ids)
    image_indices = [index for index, pid in enumerate(split.image_pids) if pid in keep]
    image_map = {index: mapped for mapped, index in enumerate(image_indices)}
    caption_indices = []
    positions = {}
    for index, image in enumerate(split.caption_images):
        position = positions.get(image, 0)
        positions[image] = position + 1
        if image in image_map and (config.persona == "both" or position == int(config.persona)):
            caption_indices.append(index)
    if config.persona != "both" and any(positions.get(index, 0) != 2 for index in image_indices):
        raise ValueError("persona selection requires a caption pair for each training record")
    return Split(
        [split.images[index] for index in image_indices],
        [split.image_pids[index] for index in image_indices],
        [split.captions[index] for index in caption_indices],
        [split.caption_pids[index] for index in caption_indices],
        [image_map[split.caption_images[index]] for index in caption_indices],
    )


def training_ids_manifest(split, config):
    ids = sorted(set(split.image_pids))
    canonical = json.dumps(ids, separators=(",", ":"))
    return {
        "ids": ids, "count": len(ids), "fraction": config.train_id_fraction,
        "seed": config.train_id_seed, "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
    }


class TrainingDataset(Dataset):
    def __init__(self, split, root, tokenizer, method, size=(384, 128), augmentation="method"):
        method = str(method).lower()
        if method not in {"rde", "irra", "cmadapter"}:
            raise ValueError("method must be 'rde', 'irra' or 'cmadapter'")
        if augmentation not in {"method", "basic"}:
            raise ValueError("augmentation must be 'method' or 'basic'")
        self.split = split
        self.root = Path(root)
        self.tokenizer = tokenizer
        self.method = method
        self.size = tuple(size)
        self.transform = transforms.Compose(
            [
                transforms.Resize(self.size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(0.5),
                transforms.Pad(10),
                transforms.RandomCrop(self.size),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
                *([transforms.RandomErasing(scale=(0.02, 0.4), value=MEAN)] if augmentation == "method" else []),
            ]
        )
        self.pid_map = {
            pid: mapped_pid
            for mapped_pid, pid in enumerate(sorted({int(pid) for pid in split.caption_pids}))
        }

    def __len__(self):
        return len(self.split.captions)

    def __getitem__(self, index):
        image_index = self.split.caption_images[index]
        image_path = check_image_path(self.root, self.split.images[image_index])
        with Image.open(image_path) as source:
            image = self.transform(source.convert("RGB"))
        caption = _tokenize(self.split.captions[index], self.tokenizer)
        item = {
            "index": index,
            "pid": self.pid_map[int(self.split.caption_pids[index])],
            "image": image,
        }
        if self.method == "rde":
            item["caption"] = _rde_text_augmentation(caption, self.tokenizer)
        elif self.method == "cmadapter":
            item["caption"] = caption
            item["hmer_ids"] = hmer_text_mask(caption, self.tokenizer)
        else:
            mlm_ids, mlm_labels = _irra_mask(caption, self.tokenizer)
            item["caption"] = caption
            item["mlm_ids"] = mlm_ids
            item["mlm_labels"] = mlm_labels
        return item


def _tokenize(caption: str, tokenizer) -> torch.Tensor:
    return tokenizer([caption])[0]


def _token_ids(tokenizer):
    return 49405, range(1, 49405)


def _rde_text_augmentation(tokens: torch.Tensor, tokenizer) -> torch.Tensor:
    mask_id, token_range = _token_ids(tokenizer)
    augmented = []
    for token in tokens.detach().cpu().tolist():
        if 0 < token < 49405:
            probability = random.random()
            if probability < 0.20:
                probability /= 0.20
                if probability < 0.6:
                    augmented.append(mask_id)
                elif probability < 0.8:
                    augmented.append(random.choice(token_range))
            else:
                augmented.append(token)
        else:
            augmented.append(token)
    result = torch.zeros_like(tokens, device="cpu")
    if augmented:
        result[: len(augmented)] = torch.as_tensor(augmented, dtype=torch.long)
    return result


def _irra_mask(tokens: torch.Tensor, tokenizer) -> tuple[torch.Tensor, torch.Tensor]:
    mask_id, token_range = _token_ids(tokenizer)
    masked = tokens.detach().cpu().clone()
    labels = torch.zeros_like(masked)
    for index, token_tensor in enumerate(masked):
        token = int(token_tensor)
        if 0 < token < 49405:
            probability = random.random()
            if probability < 0.15:
                probability /= 0.15
                if probability < 0.8:
                    masked[index] = mask_id
                elif probability < 0.9:
                    masked[index] = random.choice(token_range)
                labels[index] = token
    if labels.numel() > 1 and not bool(torch.any(labels != 0)):
        labels[1] = masked[1]
        masked[1] = mask_id
    return masked, labels


def hmer_text_mask(tokens: torch.Tensor, tokenizer) -> torch.Tensor:
    masked, _ = _irra_mask(tokens, tokenizer)
    tokens = tokens.detach().cpu()
    real = (tokens > 0) & (tokens < 49405)
    return torch.where(real, masked, tokens)


def real_split(dataset, data_root, split="val", limit=None) -> tuple[Split, Path]:
    dataset_key = str(dataset).lower()
    if dataset_key not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark dataset: {dataset}")
    annotations, image_root, image_key = resolve_dataset(
        dataset_key, Path(data_root), Path(), Path()
    )
    ids = None
    source_split = split
    if split == "val" and dataset_key in {"icfg-pedes", "rstpreid"}:
        ids_path = Path(__file__).resolve().parents[3] / "splits" / f"{dataset_key}_fold0_val_ids.json"
        ids = json.loads(ids_path.read_text())["val_ids"]
        source_split = "train"
    result = load_split(annotations, source_split, image_key, limit=limit, ids=ids, image_root=image_root)
    return result, image_root
