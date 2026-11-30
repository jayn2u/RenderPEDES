from __future__ import annotations

import torch
import torch.nn.functional as F

from .rde_irra_model import compute_sdm


def contrastive_loss(image: torch.Tensor, text: torch.Tensor, scale: torch.Tensor, pids: torch.Tensor | None, label_smoothing: float = 0.0) -> torch.Tensor:
    logits = scale * image @ text.t()
    if pids is None:
        targets = torch.eye(len(image), device=image.device)
    else:
        targets = (pids[:, None] == pids[None, :]).float()
    targets = targets / targets.sum(dim=1, keepdim=True)
    if label_smoothing > 0:
        targets = (1 - label_smoothing) * targets + label_smoothing / targets.shape[1]
    image_to_text = -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    text_to_image = -(targets * F.log_softmax(logits.t(), dim=1)).sum(dim=1).mean()
    return (image_to_text + text_to_image) / 2


def require_sdm_weight(weight: float) -> float:
    if weight != 0.0 and weight != 1.0:
        raise ValueError("SDM weight must be 0 or the pre-registered 1.0")
    return weight


def contrastive_plus_sdm(image: torch.Tensor, text: torch.Tensor, scale: torch.Tensor, pids: torch.Tensor | None, sdm_weight: float, label_smoothing: float, multi_positive: bool, contrastive_fn) -> torch.Tensor:
    require_sdm_weight(sdm_weight)
    contrastive = contrastive_fn(image, text, scale, pids if multi_positive else None, label_smoothing)
    if sdm_weight == 0.0:
        return contrastive
    if pids is None:
        raise ValueError("SDM requires identity labels")
    return contrastive + sdm_weight * compute_sdm(image, text, pids, scale, label_smoothing=label_smoothing)
