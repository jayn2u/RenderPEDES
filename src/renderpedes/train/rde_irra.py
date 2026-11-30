from __future__ import annotations

import hashlib
import json
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import open_clip
from .reportable import KEY, training_boundary, evaluation_boundary, inputs as checkpoint_inputs, load_checkpoint, provenance, require_provenance

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from .cm_adapter import CMAdapterModel
from .data import BENCHMARKS, ImageDataset, image_transform, load_split
from .diag import DIAG_GROUP, DIAG_TARGETS, diag_entry, diag_metrics, diag_score, official_split, run_diag
from .engine import _log
from ..gen.clip import PINNED_REF, resolve_clip_weights
from .metrics import retrieval_metrics
from .rde_irra_config import Config
from .rde_irra_data import TrainingDataset, real_split, synthetic_training_split, training_ids_manifest
from .rde_irra_model import RetrievalModel, compute_per_loss
from .rde_irra_solver import LRSchedulerWithWarmup, build_optimizer, confident_consensus
from .sampling import SourceRatioSampler, caption_sources, parse_source_ratio, source_weights
from .tracking import create_tracker


def build_model(config, num_classes):
    checkpoint_inputs(config, (config.init_checkpoint, config.init_adapters))
    if config.method == "cmadapter":
        return build_cm_adapter(config)
    resolved = resolve_clip_weights(None if config.init_checkpoint or config.resume else PINNED_REF)
    config.clip_weights = resolved
    backbone = open_clip.create_model(
        "ViT-B-16", pretrained=None if resolved is None else str(resolved.path),
        force_image_size=config.size, force_quick_gelu=True,
    )
    if config.init_checkpoint is not None:
        checkpoint = torch.load(config.init_checkpoint, map_location="cpu", weights_only=False)
        backbone.load_state_dict(checkpoint["model"], strict=True)
    model = RetrievalModel(
        backbone, config.method, num_classes, select_ratio=config.select_ratio,
        temperature=config.temperature, cmt_depth=config.cmt_depth,
        id_loss_weight=config.id_loss_weight, mlm_loss_weight=config.mlm_loss_weight,
        grad_checkpointing=config.grad_checkpointing,
    )
    return model.to(config.device), open_clip.get_tokenizer("ViT-B-16")


def build_cm_adapter(config):
    checkpoint_inputs(config, (config.init_checkpoint, config.init_adapters))
    resolved = resolve_clip_weights(None if config.init_checkpoint else PINNED_REF)
    config.clip_weights = resolved
    backbone = open_clip.create_model(
        "ViT-B-16", pretrained=None if resolved is None else str(resolved.path),
        force_image_size=config.size, force_quick_gelu=True,
    )
    if config.init_checkpoint is not None:
        checkpoint = torch.load(config.init_checkpoint, map_location="cpu", weights_only=False)
        backbone.load_state_dict(checkpoint["model"], strict=True)
    model = CMAdapterModel(
        backbone, rank=config.adapter_rank, temperature=config.temperature, hmer_weight=config.hmer_weight,
        hmer_tau=config.hmer_tau, image_mask_ratio=config.image_mask_ratio,
        grad_checkpointing=config.grad_checkpointing, hmer_p=config.hmer_p, label_smoothing=config.label_smoothing,
    )
    if config.init_adapters is not None and config.resume is None:
        checkpoint = torch.load(config.init_adapters, map_location="cpu", weights_only=False)
        model.load_adapter_state_dict(checkpoint["model"])
    return model.to(config.device), open_clip.get_tokenizer("ViT-B-16")


def _file_record(path):
    if path is None:
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def _sources(config, checkpoint):
    resolved = getattr(config, "clip_weights", None)
    current = {
        "clip_weights": None if resolved is None else {"ref": resolved.ref, "path": str(resolved.path), "sha256": resolved.sha256},
        "init_checkpoint": _file_record(config.init_checkpoint),
        "init_adapters": _file_record(config.init_adapters),
    }
    if checkpoint is None:
        return {**current, "resume": None}
    stored = checkpoint.get("sources") or {}
    for key, value in current.items():
        if value is not None and stored.get(key) is not None and value["sha256"] != stored[key]["sha256"]:
            raise ValueError(f"Resume {key} sha256 must match the checkpoint")
    return {**{key: value if value is not None else stored.get(key) for key, value in current.items()}, "resume": _file_record(config.resume)}


def _weights(model):
    if hasattr(model, "adapter_state_dict"):
        return model.adapter_state_dict()
    return model.state_dict()


def _load_weights(model, state):
    if hasattr(model, "load_adapter_state_dict"):
        model.load_adapter_state_dict(state)
    else:
        model.load_state_dict(state, strict=True)


def _training_split(config):
    if config.train_dataset == "synthetic":
        return synthetic_training_split(config), config.image_root
    return real_split(config.train_dataset, config.train_data_root or config.data_root, "train", config.train_limit)


def _build_ema(model, config):
    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config.ema_decay), use_buffers=False)


def _autocast(config):
    if config.amp and torch.device(config.device).type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def _sync(config):
    if torch.device(config.device).type == "cuda":
        torch.cuda.synchronize(config.device)


@torch.no_grad()
def evaluate(model, tokenizer, config, dataset, split_name):
    model.eval()
    if dataset == "synthetic":
        split = load_split(config.annotations, split_name, limit=config.eval_limit, image_root=config.image_root)
        root = config.image_root
    else:
        split, root = real_split(dataset, config.data_root, split_name, config.eval_limit)
    if not split.images or not split.captions:
        raise ValueError(f"No images or captions in {dataset} {split_name}")
    return evaluate_split(model, tokenizer, config, split, root)


@torch.no_grad()
def evaluate_split(model, tokenizer, config, split, root):
    model.eval()
    loader = DataLoader(
        ImageDataset(split, root, image_transform(config.size, train=False)),
        batch_size=config.eval_batch_size, num_workers=config.workers,
    )
    image_features, text_features = [[], []], [[], []]
    for images in loader:
        with _autocast(config):
            encoded = model.encode_image(images.to(config.device))
        for bucket, features in zip(image_features, encoded):
            if features is not None:
                bucket.append(F.normalize(features.float(), dim=-1).cpu())
    for start in range(0, len(split.captions), config.eval_batch_size):
        tokens = tokenizer(split.captions[start:start + config.eval_batch_size]).to(config.device)
        with _autocast(config):
            encoded = model.encode_text(tokens)
        for bucket, features in zip(text_features, encoded):
            if features is not None:
                bucket.append(F.normalize(features.float(), dim=-1).cpu())
    similarities = [torch.cat(text_features[0]) @ torch.cat(image_features[0]).t()]
    if config.method == "rde":
        similarities.append(torch.cat(text_features[1]) @ torch.cat(image_features[1]).t())
    qids, gids = torch.tensor(split.caption_pids), torch.tensor(split.image_pids)
    result = dict(retrieval_metrics(torch.stack(similarities).mean(0), qids, gids))
    result.update(queries=len(split.captions), gallery=len(split.images))
    if config.method == "rde":
        result["bge"] = retrieval_metrics(similarities[0], qids, gids)
        result["tse"] = retrieval_metrics(similarities[1], qids, gids)
    return result


@torch.no_grad()
def consensus_division(model, loader, config, generator):
    model.eval()
    losses = [torch.zeros(len(loader.dataset)), torch.zeros(len(loader.dataset))]
    for batch in loader:
        indices = batch["index"]
        batch = {key: value.to(config.device) for key, value in batch.items()}
        with _autocast(config):
            image_bge, image_tse = model.encode_image(batch["image"])
            text_bge, text_tse = model.encode_text(batch["caption"])
        for bucket, image, text in zip(losses, (image_bge, image_tse), (text_bge, text_tse)):
            values, _ = compute_per_loss(image.float(), text.float(), batch["pid"], tau=0.015, margin=0.1)
            bucket[indices] = values.cpu()
    return confident_consensus(
        *losses, generator, threshold=config.ccd_threshold, max_iter=config.gmm_max_iter,
        tol=config.gmm_tol, reg_covar=config.gmm_reg_covar,
    )


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state(loader_generator, consensus_generator):
    return {
        "random": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader": loader_generator.get_state(), "consensus": consensus_generator.get_state(),
    }


def _restore_rng(state, loader_generator, consensus_generator):
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    loader_generator.set_state(state["loader"].cpu())
    consensus_generator.set_state(state["consensus"].cpu())


def _worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def _flatten(values, prefix=""):
    output = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            output.update(_flatten(value, name))
        elif isinstance(value, (int, float)):
            output[name] = value
    return output


def _diag_evaluate(model, tokenizer, config, dataset, split_name):
    split, root, _, _ = official_split(dataset, config.data_root, split_name)
    if not split.images or not split.captions:
        raise ValueError(f"No images or captions in {dataset} {split_name}")
    return evaluate_split(model, tokenizer, config, split, root)


def train(config, cli_args=None, no_wandb=False, diag=False, wandb_name=None, wandb_mode=None):
    training_boundary(config, diag)
    if config.method not in ("rde", "irra", "cmadapter"):
        raise ValueError("method must be rde, irra or cmadapter")
    if config.train_dataset not in ("synthetic", "cuhk-pedes"):
        raise ValueError("train_dataset must be synthetic or cuhk-pedes")
    if not config.val_datasets:
        raise ValueError("val_datasets must be explicitly provided and nonempty")
    if any(name not in (*BENCHMARKS, "synthetic") for name in config.val_datasets):
        raise ValueError("val_datasets must name known benchmarks")
    if not config.time_target_dataset:
        raise ValueError("time_target_dataset must be explicitly provided and nonempty")
    if not config.test_datasets or any(name not in BENCHMARKS for name in config.test_datasets):
        raise ValueError("test_datasets must name known benchmarks")
    if config.select_on != "mean" and config.select_on not in config.val_datasets:
        raise ValueError("select_on must be mean or one of val_datasets")
    if config.time_target_dataset not in config.val_datasets:
        raise ValueError("time_target_dataset must be one of val_datasets")
    if config.method != "cmadapter" and (config.train_dataset != "synthetic" or config.init_adapters is not None):
        raise ValueError("Real training data and adapter initialization require cmadapter")
    if config.epochs < 1 or config.batch_size < 1 or config.max_steps_per_epoch < 0:
        raise ValueError("epochs and batch_size must be positive; max_steps_per_epoch must be nonnegative")
    if config.select_on not in ("mean", *BENCHMARKS, "synthetic") or config.time_target_dataset not in (*BENCHMARKS, "synthetic"):
        raise ValueError("Unknown validation selection or timing dataset")
    if config.persona not in ("both", "0", "1"):
        raise ValueError("persona must be both, 0 or 1")
    if not 0 < config.train_id_fraction <= 1:
        raise ValueError("train_id_fraction must be in (0, 1]")
    if isinstance(config.train_id_seed, bool) or not isinstance(config.train_id_seed, int):
        raise ValueError("train_id_seed must be an integer")
    if config.train_dataset != "synthetic" and (config.persona != "both" or config.train_id_fraction != 1.0 or config.train_id_seed != 0):
        raise ValueError("persona and identity ablations require synthetic training data")
    if config.image_augmentation not in ("method", "basic"):
        raise ValueError("image_augmentation must be method or basic")
    if config.early_stop_patience < 0:
        raise ValueError("early_stop_patience must be nonnegative")
    if not 0 <= config.ema_decay <= 1:
        raise ValueError("ema_decay must be between zero and one")
    if config.train_source_ratio is None and config.train_num_samples is not None:
        raise ValueError("train_num_samples requires train_source_ratio")
    if config.train_source_ratio is not None and (
        config.train_dataset != "synthetic"
        or (config.train_num_samples is not None and config.train_num_samples < config.batch_size)
    ):
        raise ValueError("Source sampling requires synthetic data and enough samples for one batch")
    options = {"name": wandb_name or (f"diag_{Path(config.run_dir).name}" if diag else None), "resume_dir": config.run_dir}
    if diag:
        options.update(group=DIAG_GROUP, tags=(DIAG_GROUP,))
    with create_tracker(config, cli_args, config.method, no_wandb, mode=wandb_mode, **options) as tracker:
        return _train(config, tracker, diag)


def _train(config, tracker, diag=False):
    boundary = training_boundary(config, diag)
    checkpoint = None
    if config.resume is not None:
        checkpoint = torch.load(config.resume, map_location="cpu", weights_only=False)
        if checkpoint["config"]["method"] != config.method or checkpoint["config"]["ema"] != config.ema:
            raise ValueError("Resume method and EMA setting must match the checkpoint")
        if not (Path(config.run_dir) / "best.pt").exists():
            raise ValueError("Resume run_dir must contain its selected best.pt")
        for name, default in (("persona", "both"), ("train_id_fraction", 1.0), ("train_id_seed", 0)):
            if checkpoint["config"].get(name, default) != getattr(config, name):
                raise ValueError(f"Resume {name} must match the checkpoint")
        for name in ("train_source_ratio", "train_num_samples"):
            if checkpoint["config"].get(name) != getattr(config, name):
                raise ValueError(f"Resume {name} must match the checkpoint")
        if tuple(checkpoint["config"].get("val_datasets", tuple(BENCHMARKS))) != tuple(config.val_datasets) or checkpoint["config"].get("select_on", "mean") != config.select_on:
            raise ValueError("Resume validation datasets and selection must match the checkpoint")
    _seed(config.seed)
    run = Path(config.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    split, image_root = _training_split(config)
    manifest = training_ids_manifest(split, config)
    if checkpoint is not None and checkpoint.get("train_ids_sha256", manifest["sha256"]) != manifest["sha256"]:
        raise ValueError("Resume training identities must match the checkpoint")
    (run / "done").unlink(missing_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(config), default=str, indent=2))
    if config.train_dataset == "synthetic":
        (run / "train_ids.json").write_text(json.dumps(manifest, indent=2))
    if not split.captions:
        raise ValueError("No training captions")
    model, tokenizer = build_model(config, len(set(split.caption_pids)))
    sources = _sources(config, checkpoint)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"Trainable parameters: {trainable:,} of {total:,}", flush=True)
    _log(run / "log.jsonl", {"stage": "parameters", "trainable": trainable, "total": total, "train_captions": len(split.captions), "train_ids": manifest["count"], "train_ids_sha256": manifest["sha256"]})
    dataset = TrainingDataset(split, image_root, tokenizer, config.method, size=config.size, augmentation=config.image_augmentation)
    loader_generator = torch.Generator().manual_seed(config.seed)
    consensus_generator = torch.Generator().manual_seed(config.seed)
    sampler = None
    if config.train_source_ratio is not None:
        weights, _ = source_weights(caption_sources(split), parse_source_ratio(config.train_source_ratio))
        draw_count = len(weights) if config.train_num_samples is None else config.train_num_samples
        if draw_count < config.batch_size:
            raise ValueError("Source sampling requires enough samples for one batch")
        sampler = SourceRatioSampler(weights, draw_count, config.seed)
    loader = DataLoader(
        dataset, batch_size=config.batch_size, sampler=sampler, shuffle=sampler is None,
        drop_last=sampler is not None or len(dataset) % config.batch_size == 1,
        num_workers=config.workers, pin_memory=torch.device(config.device).type == "cuda",
        generator=loader_generator, worker_init_fn=_worker_seed,
    )
    consensus_loader = loader
    if config.method == "rde" and sampler is not None:
        consensus_loader = DataLoader(
            dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.workers,
            pin_memory=torch.device(config.device).type == "cuda", worker_init_fn=_worker_seed,
            generator=consensus_generator,
        )
    if not len(loader):
        raise ValueError("Training requires at least batch_size captions")
    optimizer = build_optimizer(model, config)
    scheduler = LRSchedulerWithWarmup(
        optimizer, mode="cosine", warmup_epochs=config.warmup_epochs,
        warmup_factor=config.warmup_factor, warmup_method="linear",
        total_epochs=config.epochs if config.epochs > config.warmup_epochs else 60,
        target_lr=config.target_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and torch.device(config.device).type == "cuda")
    ema = _build_ema(model, config) if config.ema else None
    timing = {
        "training_seconds": 0.0, "wall_seconds": 0.0,
        "time_to_target_gpu_hours": None, "time_to_target_wall_hours": None,
        "time_to_best_gpu_hours": None, "time_to_best_wall_hours": None,
    }
    best, start_epoch, best_epoch = float("-inf"), 1, None
    real_best, real_best_epoch = float("-inf"), None
    if diag:
        (run / "diag_transfer.json").write_text(json.dumps({"targets": [list(target) for target in DIAG_TARGETS], "data_root": str(config.data_root), "select_on": config.select_on}, indent=2))
    if checkpoint is not None:
        _load_weights(model, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if ema is not None:
            ema.load_state_dict(checkpoint["ema"], strict=True)
        best, best_epoch = checkpoint["best"], checkpoint["best_epoch"]
        timing.update(checkpoint["timing"])
        start_epoch = checkpoint["epoch"] + 1
        _restore_rng(checkpoint["rng"], loader_generator, consensus_generator)
        if diag:
            real_best, real_best_epoch = checkpoint.get("real_best", float("-inf")), checkpoint.get("real_best_epoch")

    stopped_epoch = start_epoch - 1
    if config.step0_eval and start_epoch == 1:
        step0 = {name: evaluate(model, tokenizer, config, name, "val") for name in config.val_datasets}
        _log(run / "log.jsonl", {"stage": "step0", "val": step0})
        tracker.log(_flatten({"step0": step0}))
    for epoch in range(start_epoch, config.epochs + 1):
        if config.early_stop_patience and best_epoch is not None and epoch - 1 - best_epoch >= config.early_stop_patience:
            break
        _sync(config)
        wall_start = time.perf_counter()
        if torch.device(config.device).type == "cuda":
            torch.cuda.reset_peak_memory_stats(config.device)
        ccd = {}
        label_hat = None
        if config.method == "rde":
            ccd_start = time.perf_counter()
            label_hat, ccd = consensus_division(model, consensus_loader, config, consensus_generator)
            _sync(config)
            ccd["ccd_seconds"] = time.perf_counter() - ccd_start
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch - 1)
        losses, examples, steps = {}, 0, 0
        used_lr = optimizer.param_groups[0]["lr"]
        for batch in loader:
            batch = {key: value.to(config.device) for key, value in batch.items()}
            if label_hat is not None:
                batch["label_hat"] = label_hat[batch["index"].cpu()].to(config.device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(config):
                output = model(batch)
                loss = sum(value for key, value in output.items() if "loss" in key)
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if ema is not None and scaler.get_scale() >= old_scale:
                ema.update_parameters(model)
                with torch.no_grad():
                    for ema_buffer, model_buffer in zip(ema.module.buffers(), model.buffers()):
                        ema_buffer.copy_(model_buffer)
            examples += batch["image"].shape[0]
            steps += 1
            step_values = {key: float(value.detach()) for key, value in output.items()}
            for key, value in step_values.items():
                losses[key] = losses.get(key, 0.0) + value
            if config.log_every and steps % config.log_every == 0:
                _log(run / "log.jsonl", {"stage": "step", "epoch": epoch, "step": steps, "loss": float(loss.detach()), **step_values})
            if config.max_steps_per_epoch and steps >= config.max_steps_per_epoch:
                break
        scheduler.step()
        _sync(config)
        training_seconds = time.perf_counter() - wall_start
        timing["training_seconds"] += training_seconds
        epoch_metrics = {
            "stage": "train", "epoch": epoch, "lr": used_lr,
            **{key: value / steps for key, value in losses.items()}, **ccd,
            "epoch_seconds": training_seconds, "examples_per_second": examples / training_seconds,
            "cumulative_gpu_hours": timing["training_seconds"] / 3600,
        }
        if torch.device(config.device).type == "cuda":
            epoch_metrics.update(
                peak_vram_allocated_mb=torch.cuda.max_memory_allocated(config.device) / 1024**2,
                peak_vram_reserved_mb=torch.cuda.max_memory_reserved(config.device) / 1024**2,
            )
        _log(run / "log.jsonl", epoch_metrics)
        tracker.log(_flatten(epoch_metrics))
        eval_model = ema.module if ema is not None else model
        val = {name: evaluate(eval_model, tokenizer, config, name, "val") for name in config.val_datasets}
        _sync(config)
        timing["wall_seconds"] += time.perf_counter() - wall_start
        gpu_hours, wall_hours = timing["training_seconds"] / 3600, timing["wall_seconds"] / 3600
        if timing["time_to_target_gpu_hours"] is None and val[config.time_target_dataset]["R@1"] >= config.time_target:
            timing["time_to_target_gpu_hours"] = gpu_hours
            timing["time_to_target_wall_hours"] = wall_hours
        score = sum(value["R@1"] for value in val.values()) / len(val) if config.select_on == "mean" else val[config.select_on]["R@1"]
        if score > best:
            best, best_epoch = score, epoch
            timing["time_to_best_gpu_hours"], timing["time_to_best_wall_hours"] = gpu_hours, wall_hours
            torch.save({KEY: boundary, "model": _weights(eval_model), "epoch": epoch, "val": val, "method": config.method, "sources": sources}, run / "best.pt")
        entry = {
            "stage": "val", "epoch": epoch, "val": val, "selection_score": score,
            "best": best, "best_epoch": best_epoch,
            "cumulative_training_gpu_hours": gpu_hours, "cumulative_wall_hours": wall_hours,
            **{key: value for key, value in timing.items() if key.startswith("time_to_")},
        }
        _log(run / "log.jsonl", entry)
        tracker.log(_flatten(entry))
        if diag:
            results, seconds = run_diag(lambda dataset, split_name: _diag_evaluate(eval_model, tokenizer, config, dataset, split_name), config.device)
            if diag_score(results) > real_best:
                real_best, real_best_epoch = diag_score(results), epoch
                torch.save({KEY: boundary, "model": _weights(eval_model), "epoch": epoch, "val": val, "diag": results, "method": config.method}, run / "real_best.pt")
            _log(run / "log.jsonl", diag_entry(epoch, results, seconds, real_best, real_best_epoch))
            tracker.log({"epoch": epoch, "diag_seconds": seconds, "real_best": real_best, "real_best_epoch": real_best_epoch, **diag_metrics(results)})
        torch.save({
            KEY: boundary,
            "model": _weights(model), "ema": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "best": best, "best_epoch": best_epoch, "timing": timing,
            "rng": _rng_state(loader_generator, consensus_generator), "config": asdict(config),
            "train_ids_sha256": manifest["sha256"], "sources": sources,
            **({"real_best": real_best, "real_best_epoch": real_best_epoch} if diag else {}),
        }, run / "last.pt")
        stopped_epoch = epoch
        if config.early_stop_patience and best_epoch is not None and epoch - best_epoch >= config.early_stop_patience:
            _log(run / "log.jsonl", {"stage": "early_stop", "epoch": epoch, "best_epoch": best_epoch, "patience": config.early_stop_patience})
            break
    checkpoint = load_checkpoint(run / "best.pt", reportable=not config.diagnostic_only)
    boundary = provenance(parents=(boundary, checkpoint.get(KEY, provenance(exclusions=("unverified selected checkpoint",)))))
    _load_weights(model, checkpoint["model"])
    results = {KEY: boundary, "method": config.method, "epoch": checkpoint["epoch"], "val": checkpoint["val"], "stopped_epoch": stopped_epoch, "timing": timing,
               "clip_weights": sources["clip_weights"], "init_checkpoint": sources["init_checkpoint"], "init_adapters": sources["init_adapters"],
               "resume": sources["resume"], "test": {}}
    for name in (*config.test_datasets, *(("synthetic",) if "synthetic" in config.val_datasets else ())):
        metrics = evaluate(model, tokenizer, config, name, "test")
        result = {KEY: boundary, "dataset": name, "split": "test", "method": config.method, "epoch": checkpoint["epoch"], **metrics}
        (run / f"eval_{name}.json").write_text(json.dumps(result, indent=2))
        results["test"][name] = result
        _log(run / "log.jsonl", {"stage": "test", **result})
        tracker.log(_flatten({"test": {name: metrics}}))
        if name in BENCHMARKS:
            tracker.log_test_only(name, {key: metrics[key] for key in ("R@1", "R@5", "R@10", "mAP")})
    result_bytes = json.dumps(results, indent=2).encode()
    (run / "results.json").write_bytes(result_bytes)
    tracker.summary({"results_sha256": hashlib.sha256(result_bytes).hexdigest()})
    (run / "done").touch()
    return results
