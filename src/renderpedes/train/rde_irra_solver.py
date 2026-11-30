from __future__ import annotations

import copy
from bisect import bisect_right
from math import cos, pi
from typing import Any

import numpy as np
import torch
from sklearn.mixture import GaussianMixture


def _config_value(config: Any, name: str, default: Any):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def build_optimizer(model, config):
    base_lr = float(_config_value(config, "lr", 1e-5))
    base_weight_decay = float(_config_value(config, "weight_decay", 4e-5))
    lr_factor = float(_config_value(config, "lr_factor", 5.0))
    bias_lr_factor = float(_config_value(config, "bias_lr_factor", 2.0))
    bias_weight_decay = float(_config_value(config, "weight_decay_bias", 0.0))
    params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = base_lr
        weight_decay = base_weight_decay
        if "cross" in name:
            lr = base_lr * lr_factor
        if "bias" in name:
            lr = base_lr * bias_lr_factor
            weight_decay = bias_weight_decay
        if "classifier" in name or "mlm_head" in name:
            lr = base_lr * lr_factor
        if "visul_emb_layer" in name or "texual_emb_layer" in name:
            lr = 0.001
        params.append({"params": [parameter], "lr": lr, "weight_decay": weight_decay})
    optimizer_name = str(_config_value(config, "optimizer", "Adam")).upper()
    if optimizer_name == "SGD":
        return torch.optim.SGD(
            params,
            lr=base_lr,
            momentum=float(_config_value(config, "momentum", 0.9)),
        )
    betas = _config_value(
        config,
        "betas",
        (
            float(_config_value(config, "alpha", 0.9)),
            float(_config_value(config, "beta", 0.999)),
        ),
    )
    if optimizer_name == "ADAM":
        return torch.optim.Adam(params, lr=base_lr, betas=tuple(betas), eps=float(_config_value(config, "adam_eps", 1e-3)))
    if optimizer_name == "ADAMW":
        return torch.optim.AdamW(params, lr=base_lr, betas=tuple(betas), eps=1e-8)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


class LRSchedulerWithWarmup:
    def __init__(
        self,
        optimizer,
        milestones=(20, 50),
        gamma=0.1,
        mode="cosine",
        warmup_factor=1.0 / 3,
        warmup_epochs=10,
        warmup_method="linear",
        total_epochs=100,
        target_lr=0,
        power=0.9,
        last_epoch=-1,
    ):
        milestones = tuple(milestones)
        if list(milestones) != sorted(milestones):
            raise ValueError(f"Milestones should be increasing integers. Got {milestones}")
        if mode not in {"step", "exp", "poly", "cosine", "linear"}:
            raise ValueError(f"Unsupported learning-rate scheduler mode: {mode}")
        if warmup_method not in {"constant", "linear"}:
            raise ValueError(f"Unsupported warmup method: {warmup_method}")
        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be nonnegative")
        if total_epochs <= warmup_epochs and mode != "step":
            raise ValueError("total_epochs must be greater than warmup_epochs")
        self.optimizer = optimizer
        self.milestones = milestones
        self.gamma = gamma
        self.mode = mode
        self.warmup_factor = warmup_factor
        self.warmup_epochs = warmup_epochs
        self.warmup_method = warmup_method
        self.total_epochs = total_epochs
        self.target_lr = target_lr
        self.power = power
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.last_epoch = 0 if last_epoch < 0 else int(last_epoch)
        self._last_lr = self._compute_lrs(self.last_epoch)
        self._apply_lrs(self._last_lr)

    def _compute_lrs(self, epoch):
        if epoch < self.warmup_epochs:
            if self.warmup_method == "constant":
                warmup_factor = self.warmup_factor
            elif self.warmup_epochs == 0:
                warmup_factor = 1.0
            else:
                alpha = epoch / self.warmup_epochs
                warmup_factor = self.warmup_factor * (1 - alpha) + alpha
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        if self.mode == "step":
            return [
                base_lr * self.gamma ** bisect_right(self.milestones, epoch)
                for base_lr in self.base_lrs
            ]
        epoch_ratio = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
        if self.mode == "exp":
            return [base_lr * self.power**epoch_ratio for base_lr in self.base_lrs]
        if self.mode == "linear":
            return [base_lr * (1 - epoch_ratio) for base_lr in self.base_lrs]
        if self.mode == "poly":
            return [
                self.target_lr + (base_lr - self.target_lr) * self.power ** (1 - epoch_ratio)
                for base_lr in self.base_lrs
            ]
        factor = 0.5 * (1 + cos(pi * epoch_ratio))
        return [
            self.target_lr + (base_lr - self.target_lr) * factor
            for base_lr in self.base_lrs
        ]

    def _apply_lrs(self, rates):
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["lr"] = rate

    def step(self, epoch=None):
        self.last_epoch = self.last_epoch + 1 if epoch is None else int(epoch)
        self._last_lr = self._compute_lrs(self.last_epoch)
        self._apply_lrs(self._last_lr)

    def get_last_lr(self):
        return list(self._last_lr)

    def get_lr(self):
        return self.get_last_lr()

    def state_dict(self):
        return {
            key: copy.deepcopy(value)
            for key, value in vars(self).items()
            if key != "optimizer"
        }

    def load_state_dict(self, state_dict):
        for key, value in state_dict.items():
            if key != "optimizer":
                setattr(self, key, copy.deepcopy(value))
        self._apply_lrs(self._last_lr)


def split_prob(prob, threshld):
    probabilities = np.asarray(prob)
    if probabilities.ndim != 1:
        probabilities = probabilities.reshape(-1)
    if probabilities.size == 0:
        return np.zeros(0, dtype=np.int64)
    if probabilities.min() > threshld:
        threshld = np.sort(probabilities)[len(probabilities) // 100]
    return (probabilities > threshld).astype(np.int64)


def _loss_array(losses):
    if torch.is_tensor(losses):
        values = losses.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        values = np.asarray(losses, dtype=np.float64)
    values = values.reshape(-1)
    if not np.all(np.isfinite(values)):
        raise ValueError("losses must contain only finite values")
    return values


def _fit_clean_probability(values, max_iter, tol, reg_covar):
    if values.size < 2:
        return np.zeros(values.size, dtype=np.float64)
    mixture = GaussianMixture(
        n_components=2,
        max_iter=max_iter,
        tol=tol,
        reg_covar=reg_covar,
    )
    matrix = values.reshape(-1, 1)
    mixture.fit(matrix)
    probabilities = mixture.predict_proba(matrix)
    return probabilities[:, int(np.argmin(mixture.means_.reshape(-1)))]


def confident_consensus(
    bge_losses,
    tse_losses,
    generator,
    threshold=0.5,
    max_iter=10,
    tol=1e-2,
    reg_covar=5e-4,
):
    bge = _loss_array(bge_losses)
    tse = _loss_array(tse_losses)
    if bge.size != tse.size:
        raise ValueError("bge_losses and tse_losses must have the same number of samples")
    count = bge.size
    if count == 0:
        empty = torch.empty(0, dtype=torch.float32)
        return empty, {
            "clean_ratio": 0.0,
            "bge_clean_ratio": 0.0,
            "tse_clean_ratio": 0.0,
            "consensus_2": 0,
            "consensus_1": 0,
            "consensus_0": 0,
        }
    if max_iter < 1 or tol < 0 or reg_covar <= 0:
        raise ValueError("max_iter, tol, and reg_covar must be valid positive values")
    bge_span = float(bge.max() - bge.min())
    tse_span = float(tse.max() - tse.min())
    bge_normalized = (bge - bge.min()) / bge_span if bge_span else np.zeros_like(bge)
    tse_normalized = (tse - tse.min()) / tse_span if tse_span else np.zeros_like(tse)
    bge_probability = _fit_clean_probability(bge_normalized, max_iter, tol, reg_covar)
    tse_probability = _fit_clean_probability(tse_normalized, max_iter, tol, reg_covar)
    bge_clean = torch.from_numpy(split_prob(bge_probability, threshold)).to(torch.long)
    tse_clean = torch.from_numpy(split_prob(tse_probability, threshold)).to(torch.long)
    consensus = bge_clean + tse_clean
    counts = torch.bincount(consensus, minlength=3)
    label_hat = (consensus == 2).to(torch.float32)
    ambiguous = torch.nonzero(consensus == 1, as_tuple=False).flatten()
    if ambiguous.numel():
        if generator is None:
            tie_breaks = torch.randint(0, 2, (ambiguous.numel(),), dtype=torch.long)
        else:
            tie_breaks = torch.randint(
                0, 2, (ambiguous.numel(),), generator=generator, dtype=torch.long
            )
        label_hat[ambiguous] = tie_breaks.to(torch.float32)
    stats = {
        "clean_ratio": float(label_hat.mean().item()),
        "bge_clean_ratio": float(bge_clean.float().mean().item()),
        "tse_clean_ratio": float(tse_clean.float().mean().item()),
        "consensus_2": int(counts[2].item()),
        "consensus_1": int(counts[1].item()),
        "consensus_0": int(counts[0].item()),
    }
    return label_hat, stats
