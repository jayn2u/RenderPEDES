from __future__ import annotations

import json
import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path

import open_clip
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import BENCHMARKS, ImageDataset, PairDataset, Split, image_transform, load_split, resolve_dataset
from .diag import DIAG_GROUP, DIAG_TARGETS, diag_entry, diag_metrics, diag_score, run_diag
from .lora import apply_lora, merged_state_dict
from .loss import contrastive_loss, contrastive_plus_sdm, require_sdm_weight
from .metrics import retrieval_metrics
from .tracking import create_tracker
from .subset import load_training_split
from .sampling import SourceRatioSampler, caption_sources, parse_source_ratio, source_weights
from ..gen.clip import PINNED_REF, resolve_clip_weights
from ..gen.fingerprint import sha256_file


@dataclass
class Config:
    annotations: Path
    image_root: Path
    run_dir: Path
    model: str = "ViT-B-16"
    pretrained: str | None = PINNED_REF
    height: int = 384
    width: int = 128
    batch_size: int = 64
    eval_batch_size: int = 128
    epochs: int = 10
    early_stop_patience: int = 5
    early_stop_metric: str = "R@1"
    augmentation: str = "basic"
    lr: float = 1e-5
    weight_decay: float = 0.2
    warmup_epochs: float = 1.0
    workers: int = 4
    multi_positive: bool = True
    amp: bool = True
    device: str = "cuda"
    seed: int = 0
    max_steps: int = 0
    ks: tuple[int, ...] = field(default=(1, 5, 10))
    dataset: str = "custom"
    image_key: str | None = None
    limit: int | None = None
    init_checkpoint: Path | None = None
    resume: Path | None = None
    data_root: Path | None = None
    train_persona: str = "both"
    train_id_fraction: float = 1.0
    train_id_seed: int = 0
    train_subset: dict | None = None
    lora_rank: int = 0
    lora_alpha: float = 32.0
    label_smoothing: float = 0.0
    input_mode: str = "squash"
    force_quick_gelu: bool | None = None
    train_source_ratio: str | None = None
    train_num_samples: int | None = None
    train_sampler: dict | None = None
    sdm_weight: float = 0.0

    def __post_init__(self):
        self.clip_weights = None

    @property
    def size(self) -> tuple[int, int]:
        return (self.height, self.width)


def quick_gelu(config: Config) -> bool:
    if config.force_quick_gelu is not None:
        return config.force_quick_gelu
    if hasattr(config, "clip_weights") and config.clip_weights is None:
        return config.pretrained == PINNED_REF
    return resolve_clip_weights(config.pretrained) is not None


def clip_weight_info(config: Config) -> dict | None:
    if hasattr(config, "clip_weights"):
        resolved = config.clip_weights
    else:
        resolved = resolve_clip_weights(config.pretrained)
    return None if resolved is None else {"ref": resolved.ref, "path": str(resolved.path), "sha256": resolved.sha256}


def reset_peak_vram(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_vram(device: str) -> dict | None:
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return None
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    return {"scope": "process", "device": torch.cuda.get_device_name(device), "max_memory_allocated_bytes": allocated,
            "max_memory_allocated_mib": round(allocated / 2**20, 1), "max_memory_reserved_bytes": reserved, "max_memory_reserved_mib": round(reserved / 2**20, 1)}


def checkpoint_record(path) -> dict | None:
    return None if path is None else {"path": str(path), "sha256": sha256_file(path)}


def build_model(config: Config):
    resolved = resolve_clip_weights(config.pretrained)
    config.clip_weights = resolved
    model = open_clip.create_model(
        config.model, pretrained=None if resolved is None else str(resolved.path), force_image_size=config.size,
        force_quick_gelu=quick_gelu(config),
    )
    tokenizer = open_clip.get_tokenizer(config.model)
    return model.to(config.device), tokenizer


def _autocast(config: Config):
    if config.amp and config.device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def load_model_weights(model, checkpoint: Path):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)


def has_split(config: Config, split_name: str) -> bool:
    if config.dataset == "custom" or split_name in BENCHMARKS[config.dataset][3]:
        return True
    return split_name == "val" and any(
        record["split"] == "val" for record in json.loads(Path(config.annotations).read_text())
    )


@torch.no_grad()
def evaluate(model, tokenizer, config: Config, split_name: str) -> dict[str, float]:
    model.eval()
    if not has_split(config, split_name):
        raise ValueError(f"{config.dataset} has no {split_name} split")
    split = load_split(config.annotations, split_name, config.image_key, config.limit, image_root=config.image_root)
    return evaluate_split(model, tokenizer, config, split, split_name)


@torch.no_grad()
def evaluate_split(model, tokenizer, config: Config, split: Split, split_name: str) -> dict[str, float]:
    model.eval()
    if not split.images or not split.captions:
        raise ValueError(f"No images or captions in {split_name} split")
    images = DataLoader(
        ImageDataset(split, config.image_root, image_transform(config.size, train=False, input_mode=config.input_mode)),
        batch_size=config.eval_batch_size, num_workers=config.workers,
    )
    image_features = []
    for pixels in images:
        with _autocast(config):
            image_features.append(F.normalize(model.encode_image(pixels.to(config.device)).float(), dim=-1))
    text_features = []
    for start in range(0, len(split.captions), config.eval_batch_size):
        tokens = tokenizer(split.captions[start:start + config.eval_batch_size]).to(config.device)
        with _autocast(config):
            text_features.append(F.normalize(model.encode_text(tokens).float(), dim=-1))
    similarity = (torch.cat(text_features) @ torch.cat(image_features).t()).cpu()
    metrics = retrieval_metrics(similarity, torch.tensor(split.caption_pids), torch.tensor(split.image_pids), config.ks)
    metrics["queries"], metrics["gallery"] = len(split.captions), len(split.images)
    return metrics


def _schedule(optimizer, base_lr: float, step: int, warmup: int, total: int):
    if step < warmup:
        lr = base_lr * (step + 1) / warmup
    else:
        lr = 0.5 * base_lr * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def _log(path: Path, entry: dict):
    print(json.dumps(entry), flush=True)
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def real_annotation_path(config: Config, dataset: str) -> Path:
    return resolve_dataset(dataset, config.data_root, config.annotations, config.image_root)[0]


def _diag_evaluate(model, tokenizer, config: Config, dataset: str, split_name: str) -> dict[str, float]:
    annotations = real_annotation_path(config, dataset)
    _, image_root, image_key = resolve_dataset(dataset, config.data_root, config.annotations, config.image_root)
    return evaluate(model, tokenizer, replace(config, dataset=dataset, annotations=annotations, image_root=image_root, image_key=image_key, limit=None), split_name)


def finetune(config: Config, cli_args=None, no_wandb=False, diag=False) -> dict:
    options = {"resume_dir": config.run_dir}
    if diag:
        options.update(group=DIAG_GROUP, tags=(DIAG_GROUP,))
    with create_tracker(config, cli_args, "finetune", no_wandb, **options) as tracker:
        return _finetune(config, tracker, diag)


def _finetune(config: Config, tracker, diag=False) -> dict:
    checkpoint = None
    saved = {}
    if config.resume is not None:
        checkpoint = torch.load(config.resume, map_location="cpu", weights_only=False)
        saved = checkpoint.get("config", {})
        for key in ("dataset", "data_root", "init_checkpoint", "seed", "lr"):
            current = getattr(config, key)
            previous = saved.get(key)
            if key not in saved or (str(previous) if previous is not None else None) != (str(current) if current is not None else None):
                raise ValueError(f"Resume config mismatch: {key}")
        for key, default in (("train_persona", "both"), ("train_id_fraction", 1.0), ("train_id_seed", 0), ("train_source_ratio", None), ("train_num_samples", None), ("lora_rank", 0), ("lora_alpha", 32.0), ("label_smoothing", 0.0), ("input_mode", "squash"), ("sdm_weight", 0.0)):
            if saved.get(key, default) != getattr(config, key):
                raise ValueError(f"Resume config mismatch: {key}")
        recorded = (checkpoint.get("results") or {}).get("init_checkpoint")
        if recorded is not None and config.init_checkpoint is not None and Path(config.init_checkpoint).is_file():
            if sha256_file(config.init_checkpoint) != recorded["sha256"]:
                raise ValueError("Resume config mismatch: init_checkpoint_sha256")
    if config.train_source_ratio is not None:
        parse_source_ratio(config.train_source_ratio)
    if config.train_num_samples is not None:
        if config.train_source_ratio is None:
            raise ValueError("train_num_samples requires train_source_ratio")
        if config.train_num_samples < 1:
            raise ValueError("train_num_samples must be positive")
    require_sdm_weight(config.sdm_weight)
    has_val = has_split(config, "val")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    run = Path(config.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(config), default=str, indent=2))
    log = run / "log.jsonl"

    reset_peak_vram(config.device)
    model, tokenizer = build_model(config)
    init_checkpoint = checkpoint_record(config.init_checkpoint) if config.resume is None else None
    if init_checkpoint is not None:
        load_model_weights(model, config.init_checkpoint)
        _log(log, {"stage": "initialization", "checkpoint": init_checkpoint["path"], "sha256": init_checkpoint["sha256"], "weights_only": True})
    if config.lora_rank:
        apply_lora(model, config.lora_rank, config.lora_alpha)
        _log(log, {"stage": "lora", "rank": config.lora_rank, "alpha": config.lora_alpha, "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    if config.resume is None:
        results = {"init_checkpoint": init_checkpoint, "zero_shot": {split: evaluate(model, tokenizer, config, split) for split in (("val", "test") if has_val else ("test",))}}
        _log(log, {"stage": "zero_shot", **results["zero_shot"]})
        tracker.log({f"zero_shot/{split}/{key}": value for split, metrics in results["zero_shot"].items() for key, value in metrics.items()})
    else:
        results = {}

    train, config.train_subset = load_training_split(
        config.annotations, config.image_key, config.train_persona,
        config.train_id_fraction, config.train_id_seed, loader=partial(load_split, image_root=config.image_root),
    )
    if checkpoint is not None and saved.get("train_subset") is not None and saved["train_subset"] != config.train_subset:
        raise ValueError("Resume config mismatch: train_subset")
    sampler = None
    if config.train_source_ratio is not None:
        weights, config.train_sampler = source_weights(caption_sources(train), parse_source_ratio(config.train_source_ratio))
        num_samples = len(weights) if config.train_num_samples is None else config.train_num_samples
        if config.train_num_samples is not None:
            config.train_sampler["num_samples"] = num_samples
        sampler = SourceRatioSampler(weights, num_samples, config.seed)
    if checkpoint is not None and saved.get("train_sampler") != config.train_sampler:
        raise ValueError("Resume config mismatch: train_sampler")
    (run / "config.json").write_text(json.dumps(asdict(config), default=str, indent=2))
    loader = DataLoader(
        PairDataset(train, config.image_root, image_transform(config.size, train=True, augmentation=config.augmentation, input_mode=config.input_mode), tokenizer),
        batch_size=config.batch_size, shuffle=sampler is None, sampler=sampler, drop_last=len(train.captions) > config.batch_size,
        num_workers=config.workers, pin_memory=config.device.startswith("cuda"),
    )
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2 and "embedding" not in n]
    other = [p for n, p in model.named_parameters() if p.requires_grad and not (p.ndim >= 2 and "embedding" not in n)]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay}, {"params": other, "weight_decay": 0.0}],
        lr=config.lr, betas=(0.9, 0.98), eps=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and config.device.startswith("cuda"))
    total = config.epochs * len(loader)
    if config.max_steps:
        total = min(total, config.max_steps)
    warmup = min(int(config.warmup_epochs * len(loader)), max(total - 1, 1))

    best, step, stale = -math.inf, 0, 0
    start_epoch = 0
    real_best, real_best_epoch = -math.inf, None
    if diag:
        if config.data_root is None:
            raise ValueError("diag transfer requires data_root")
        (run / "diag_transfer.json").write_text(json.dumps({"targets": [list(target) for target in DIAG_TARGETS], "data_root": str(config.data_root), "early_stop_metric": config.early_stop_metric}, indent=2))
    if config.resume is not None:
        assert checkpoint is not None
        if "optimizer" not in checkpoint:
            raise ValueError("Resume requires a full finetune checkpoint")
        if has_val and not (run / "best.pt").is_file():
            raise ValueError("Resume run_dir must contain its selected best.pt")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        best, step, stale = checkpoint["best"], checkpoint["step"], checkpoint["stale"]
        results = checkpoint["results"]
        start_epoch = checkpoint["epoch"] + 1
        if diag:
            real_best, real_best_epoch = checkpoint.get("real_best", -math.inf), checkpoint.get("real_best_epoch")
        torch.set_rng_state(checkpoint["torch_rng"])
        random.setstate(checkpoint["random_rng"])
        if "numpy_rng" in checkpoint:
            state = checkpoint["numpy_rng"]
            np.random.set_state((state[0], np.array(state[1], dtype=np.uint32), *state[2:]))
        if config.device.startswith("cuda"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    for epoch in range(start_epoch, config.epochs):
        if step >= total or (has_val and config.early_stop_patience > 0 and stale >= config.early_stop_patience):
            break
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        started, losses = time.time(), []
        for pixels, tokens, pids in loader:
            if step >= total:
                break
            lr = _schedule(optimizer, config.lr, step, warmup, total)
            pixels, tokens, pids = pixels.to(config.device), tokens.to(config.device), pids.to(config.device)
            with _autocast(config):
                image = F.normalize(model.encode_image(pixels), dim=-1)
                text = F.normalize(model.encode_text(tokens), dim=-1)
                loss = contrastive_plus_sdm(image.float(), text.float(), model.logit_scale.exp().float(), pids, config.sdm_weight, config.label_smoothing, config.multi_positive, contrastive_loss)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                model.logit_scale.clamp_(0, math.log(100))
            losses.append(loss.item())
            step += 1
            tracker.log({"train/loss": loss.item(), "train/lr": lr, "train/step": step})
            if step % 50 == 0:
                _log(log, {"stage": "train", "epoch": epoch, "step": step, "loss": loss.item(), "lr": lr})
        val = evaluate(model, tokenizer, config, "val") if has_val else {}
        tracker.log({"epoch": epoch, **{f"val/{key}": value for key, value in val.items()}})
        _log(log, {"stage": "val" if has_val else "epoch", "epoch": epoch, "step": step, "loss": sum(losses) / max(len(losses), 1), "seconds": round(time.time() - started, 1), **val})
        if has_val:
            if val[config.early_stop_metric] > best:
                best, stale = val[config.early_stop_metric], 0
                torch.save({"model": merged_state_dict(model) if config.lora_rank else model.state_dict(), "epoch": epoch, "val": val}, run / "best.pt")
            else:
                stale += 1
        if diag:
            diag_results, diag_seconds = run_diag(lambda dataset, split_name: _diag_evaluate(model, tokenizer, config, dataset, split_name), config.device)
            if diag_score(diag_results) > real_best:
                real_best, real_best_epoch = diag_score(diag_results), epoch
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": val, "diag": diag_results}, run / "real_best.pt")
            _log(log, diag_entry(epoch, diag_results, diag_seconds, real_best, real_best_epoch))
            tracker.log({"epoch": epoch, "diag_seconds": diag_seconds, "real_best": real_best, "real_best_epoch": real_best_epoch, **diag_metrics(diag_results)})
        torch.save({
            "model": model.state_dict(), "epoch": epoch, "val": val,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "best": best, "step": step, "stale": stale, "results": results,
            "torch_rng": torch.get_rng_state(), "random_rng": random.getstate(),
            "numpy_rng": (np.random.get_state()[0], np.random.get_state()[1].tolist(), *np.random.get_state()[2:]),
            "config": json.loads(json.dumps(asdict(config), default=str)),
            "cuda_rng": torch.cuda.get_rng_state_all() if config.device.startswith("cuda") else None,
            **({"real_best": real_best, "real_best_epoch": real_best_epoch} if diag else {}),
        }, run / "last.pt")
        if step >= total or (has_val and config.early_stop_patience > 0 and stale >= config.early_stop_patience):
            break

    checkpoint = torch.load(run / ("best.pt" if has_val else "last.pt"), map_location=config.device, weights_only=False)
    if config.lora_rank and has_val:
        del model
        model, tokenizer = build_model(config)
    model.load_state_dict(checkpoint["model"])
    results["clip_weights"] = clip_weight_info(config)
    results["finetuned"] = {"epoch": checkpoint["epoch"], "val": checkpoint["val"], "test": evaluate(model, tokenizer, config, "test")}
    results["train_subset"] = config.train_subset
    if config.train_sampler is not None:
        results["train_sampler"] = config.train_sampler
    if config.sdm_weight != 0.0:
        results["sdm_weight"] = config.sdm_weight
    results["peak_vram"] = peak_vram(config.device)
    _log(log, {"stage": "test", **results["finetuned"]["test"], "peak_vram": results["peak_vram"]})
    tracker.log({f"test/{key}": value for key, value in results["finetuned"]["test"].items()})
    (run / "results.json").write_text(json.dumps(results, indent=2))
    print(table(results, config.ks))
    return results


def evaluate_checkpoint(config: Config, checkpoint: Path | None, split: str, cli_args=None, no_wandb=False) -> dict:
    with create_tracker(config, cli_args, "evaluate", no_wandb) as tracker:
        reset_peak_vram(config.device)
        model, tokenizer = build_model(config)
        record = checkpoint_record(checkpoint)
        if checkpoint is not None:
            model.load_state_dict(torch.load(checkpoint, map_location=config.device)["model"])
        metrics = evaluate(model, tokenizer, config, split)
        tracker.log({f"eval/{config.dataset}/{split}/{key}": value for key, value in metrics.items()})
        return {"dataset": config.dataset, "split": split, "checkpoint": record, "clip_weights": clip_weight_info(config), **metrics, "peak_vram": peak_vram(config.device)}


def table(results: dict, ks=(1, 5, 10)) -> str:
    columns = [f"R@{k}" for k in ks] + ["mAP"]
    lines = [f"{'model':<12}{'split':<7}" + "".join(f"{c:>9}" for c in columns)]
    for name in ("zero_shot", "finetuned"):
        for split in ("val", "test"):
            metrics = results.get(name, {}).get(split)
            if metrics:
                lines.append(f"{name:<12}{split:<7}" + "".join(f"{metrics[c]:>9.2f}" for c in columns))
    return "\n".join(lines)
