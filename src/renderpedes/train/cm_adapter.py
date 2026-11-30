from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .rde_irra_model import _project, compute_sdm


class CMAdapter(nn.Module):
    def __init__(self, visual_width, text_width, rank):
        super().__init__()
        self.down_v = nn.Linear(visual_width, rank)
        self.up_v = nn.Linear(rank, visual_width)
        self.down_t = nn.Linear(text_width, rank)
        self.up_t = nn.Linear(rank, text_width)
        self.shared = nn.Linear(rank, rank)
        for layer in (self.up_v, self.up_t):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def visual(self, features):
        return self.up_v(F.gelu(self.shared(self.down_v(features))))

    def text(self, features):
        return self.up_t(F.gelu(self.shared(self.down_t(features))))


def hmer_log_distribution(features, tau):
    return F.log_softmax(F.normalize(features.float(), dim=-1) / tau, dim=-1)


def symmetric_kl_log(log_p, log_q):
    forward = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    backward = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    return (0.5 * (forward + backward)).mean()


def symmetric_kl(first, second, tau):
    return symmetric_kl_log(hmer_log_distribution(first, tau), hmer_log_distribution(second, tau))


def batch_log_distribution(queries, keys, tau):
    similarity = F.normalize(queries.float(), dim=-1) @ F.normalize(keys.detach().float(), dim=-1).t()
    return F.log_softmax(similarity / tau, dim=-1)


def batch_symmetric_kl(clean, masked, keys, tau):
    return symmetric_kl_log(batch_log_distribution(clean, keys, tau), batch_log_distribution(masked, keys, tau))


def mask_patches(images, patch_size, ratio, generator=None):
    batch, _, height, width = images.shape
    patch_height, patch_width = patch_size
    if height % patch_height or width % patch_width:
        raise ValueError("Image size must be divisible by the patch size")
    rows, columns = height // patch_height, width // patch_width
    count = rows * columns
    masked = int(round(ratio * count))
    scores = torch.rand(batch, count, device=images.device, generator=generator)
    keep = torch.ones(batch, count, device=images.device, dtype=images.dtype)
    if masked:
        keep.scatter_(1, scores.argsort(dim=1)[:, :masked], 0)
    keep = keep.view(batch, 1, rows, 1, columns, 1).expand(batch, 1, rows, patch_height, columns, patch_width)
    return images * keep.reshape(batch, 1, height, width)


class CMAdapterModel(nn.Module):
    def __init__(self, backbone, rank=32, temperature=0.02, hmer_weight=0.3, hmer_tau=0.02, image_mask_ratio=0.3, grad_checkpointing=False, hmer_p="batch", label_smoothing=0.0):
        super().__init__()
        if temperature <= 0 or hmer_tau <= 0:
            raise ValueError("temperature and hmer_tau must be positive")
        if hmer_p not in ("batch", "featdim"):
            raise ValueError("hmer_p must be batch or featdim")
        if not 0 <= label_smoothing < 1:
            raise ValueError("label_smoothing must be in [0, 1)")
        if rank < 1:
            raise ValueError("rank must be positive")
        if not 0 <= image_mask_ratio < 1:
            raise ValueError("image_mask_ratio must be in [0, 1)")
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        visual_blocks = backbone.visual.transformer.resblocks
        text_blocks = backbone.transformer.resblocks
        if len(visual_blocks) != len(text_blocks):
            raise ValueError("CM-Adapter requires encoders of equal depth")
        visual_width = backbone.visual.transformer.width
        text_width = backbone.transformer.width
        self.cm_adapters = nn.ModuleList(
            nn.ModuleDict({"attn": CMAdapter(visual_width, text_width, rank), "mlp": CMAdapter(visual_width, text_width, rank)})
            for _ in visual_blocks
        )
        self.method = "cmadapter"
        self.rank = rank
        self.hmer_weight = hmer_weight
        self.hmer_tau = hmer_tau
        self.hmer_p = hmer_p
        self.label_smoothing = label_smoothing
        self.image_mask_ratio = image_mask_ratio
        self.grad_checkpointing = grad_checkpointing
        patch = backbone.visual.patch_size
        self.patch_size = tuple(patch) if isinstance(patch, (tuple, list)) else (patch, patch)
        self.register_buffer("logit_scale", torch.tensor(1.0 / temperature, dtype=torch.float32))

    def trainable_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def adapter_state_dict(self):
        return {key: value for key, value in self.state_dict().items() if key.startswith("cm_adapters.")}

    def load_adapter_state_dict(self, state):
        state = {key: value for key, value in state.items() if key.startswith("cm_adapters.")}
        expected = self.adapter_state_dict()
        if set(state) != set(expected) or any(state[key].shape != value.shape for key, value in expected.items()):
            raise ValueError("Adapter checkpoint does not match the model")
        self.load_state_dict(state, strict=False)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @staticmethod
    def _block(block, adapter, features, attn_mask, branch):
        features = features + block.ls_1(block.attention(block.ln_1(features), attn_mask=attn_mask))
        features = features + getattr(adapter["attn"], branch)(features)
        features = features + block.ls_2(block.mlp(block.ln_2(features)))
        return features + getattr(adapter["mlp"], branch)(features)

    def _transformer(self, blocks, features, attn_mask, branch):
        for block, adapter in zip(blocks, self.cm_adapters):
            if self.grad_checkpointing and self.training:
                features = checkpoint(self._block, block, adapter, features, attn_mask, branch, use_reentrant=False)
            else:
                features = self._block(block, adapter, features, attn_mask, branch)
        return features

    def image_features(self, images):
        visual = self.backbone.visual
        features = self._transformer(visual.transformer.resblocks, visual._embeds(images), None, "visual")
        return _project(visual.ln_post(features)[:, 0], visual.proj).float()

    def text_features(self, tokens):
        backbone = self.backbone
        cast_dtype = backbone.transformer.get_cast_dtype()
        features = backbone.token_embedding(tokens).to(cast_dtype) + backbone.positional_embedding.to(cast_dtype)
        features = self._transformer(backbone.transformer.resblocks, features, backbone.attn_mask, "text")
        features = backbone.ln_final(features)
        features = features[torch.arange(features.shape[0], device=features.device), tokens.argmax(dim=-1)]
        return _project(features, backbone.text_projection).float()

    def encode_image(self, images):
        return self.image_features(images), None

    def encode_text(self, tokens):
        return self.text_features(tokens), None

    def forward(self, batch):
        images, captions, pids = batch["image"], batch["caption"], batch["pid"].long()
        hmer = self.hmer_weight > 0 and "hmer_ids" in batch
        count = images.shape[0]
        if hmer:
            masked_images = mask_patches(images, self.patch_size, self.image_mask_ratio)
            image_all = self.image_features(torch.cat([images, masked_images]))
            text_all = self.text_features(torch.cat([captions, batch["hmer_ids"]]))
            image, text = image_all[:count], text_all[:count]
        else:
            image, text = self.image_features(images), self.text_features(captions)
        ret = {"temperature": self.logit_scale.reciprocal()}
        with torch.autocast(device_type=image.device.type, enabled=False):
            ret["sdm_loss"] = compute_sdm(image.float(), text.float(), pids, self.logit_scale, label_smoothing=self.label_smoothing)
            if hmer:
                if self.hmer_p == "batch":
                    hmer_image = batch_symmetric_kl(image, image_all[count:], text, self.hmer_tau)
                    hmer_text = batch_symmetric_kl(text, text_all[count:], image, self.hmer_tau)
                else:
                    hmer_image = symmetric_kl(image, image_all[count:], self.hmer_tau)
                    hmer_text = symmetric_kl(text, text_all[count:], self.hmer_tau)
                total = hmer_image + hmer_text
                ret["hmer_loss"] = self.hmer_weight * total
                ret["hmer_raw"] = total.detach()
                ret["hmer_image"] = hmer_image.detach()
                ret["hmer_text"] = hmer_text.detach()
        return ret


__all__ = ["CMAdapter", "CMAdapterModel", "batch_log_distribution", "batch_symmetric_kl", "hmer_log_distribution", "mask_patches", "symmetric_kl", "symmetric_kl_log"]
