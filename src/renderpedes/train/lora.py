from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class LoRADelta(nn.Module):
    def __init__(self, out_features: int, in_features: int, rank: int, alpha: float, rows: tuple[tuple[int, int], ...] | None = None):
        super().__init__()
        self.rows = rows or ((0, out_features),)
        self.scale = alpha / rank
        self.lora_a = nn.ParameterList(nn.Parameter(torch.empty(rank, in_features)) for _ in self.rows)
        self.lora_b = nn.ParameterList(nn.Parameter(torch.zeros(stop - start, rank)) for start, stop in self.rows)
        for weight in self.lora_a:
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))

    def delta(self, weight: torch.Tensor) -> torch.Tensor:
        delta = torch.zeros_like(weight)
        for (start, stop), a, b in zip(self.rows, self.lora_a, self.lora_b):
            delta[start:stop] = (b @ a).to(weight.dtype) * self.scale
        return delta

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        return weight + self.delta(weight)


def _blocks(model):
    yield from model.visual.transformer.resblocks
    yield from model.transformer.resblocks


def apply_lora(model, rank: int = 16, alpha: float = 32.0, train_logit_scale: bool = True):
    if rank < 1:
        raise ValueError("rank must be positive")
    model.requires_grad_(False)
    for block in _blocks(model):
        attention = block.attn
        width = attention.embed_dim
        if not isinstance(attention, nn.MultiheadAttention) or not attention._qkv_same_embed_dim:
            raise ValueError("LoRA expects nn.MultiheadAttention with packed in_proj_weight")
        rows = ((0, width), (2 * width, 3 * width))
        parametrize.register_parametrization(attention, "in_proj_weight", LoRADelta(3 * width, width, rank, alpha, rows))
        for linear in (block.mlp.c_fc, block.mlp.c_proj):
            parametrize.register_parametrization(linear, "weight", LoRADelta(linear.out_features, linear.in_features, rank, alpha))
    model.logit_scale.requires_grad_(train_logit_scale)
    return model


def merged_state_dict(model) -> dict[str, torch.Tensor]:
    state = {}
    for name, value in model.state_dict().items():
        if ".parametrizations." not in name:
            state[name] = value
            continue
        prefix, rest = name.split(".parametrizations.", 1)
        attribute, kind = rest.split(".", 1)
        if kind != "original":
            continue
        module = model.get_submodule(prefix)
        state[f"{prefix}.{attribute}"] = getattr(module, attribute).detach().clone()
    return state


def trainable_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
