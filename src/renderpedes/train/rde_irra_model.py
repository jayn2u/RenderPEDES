from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from open_clip.transformer import LayerNormFp32, QuickGELU, Transformer


def _l2norm(features: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return features / (features.square().sum(dim=dim, keepdim=True).sqrt() + eps)


def _project(features: torch.Tensor, projection) -> torch.Tensor:
    if projection is None:
        return features
    if isinstance(projection, nn.Linear):
        return projection(features)
    return features @ projection


class OpenCLIPTokenExtractor:
    def __init__(self, backbone):
        self.backbone = backbone

    def _run_transformer(self, transformer, features, attn_mask=None, grad_checkpointing=False, training=False):
        blocks = transformer.resblocks
        if len(blocks) == 0:
            raise ValueError("The OpenCLIP transformer has no residual blocks")
        for block in blocks[:-1]:
            if grad_checkpointing and training:
                features = checkpoint(block, features, None, None, attn_mask, use_reentrant=False)
            else:
                features = block(features, attn_mask=attn_mask)
        block = blocks[-1]
        attention = block.attn
        if not isinstance(attention, nn.MultiheadAttention):
            raise TypeError("Token extraction requires OpenCLIP MultiheadAttention blocks")
        if not attention.batch_first:
            raise ValueError("Token extraction requires batch-first OpenCLIP transformer blocks")
        mask = attn_mask
        if mask is not None:
            mask = mask.to(device=features.device, dtype=features.dtype)
        normalized = block.ln_1(features)
        attended, weights = attention(
            normalized,
            normalized,
            normalized,
            attn_mask=mask,
            need_weights=True,
            average_attn_weights=True,
        )
        features = features + block.ls_1(attended)
        features = features + block.ls_2(block.mlp(block.ln_2(features)))
        return features, weights

    def extract_image_tokens(self, images, grad_checkpointing=False, training=False):
        visual = self.backbone.visual
        if getattr(visual, "attn_pool", None) is not None:
            raise ValueError("Token extraction currently requires a non-attentional OpenCLIP ViT pool")
        features = visual._embeds(images)
        features, attention = self._run_transformer(
            visual.transformer,
            features,
            grad_checkpointing=grad_checkpointing,
            training=training,
        )
        token_features = _project(visual.ln_post(features), visual.proj)
        return token_features, attention

    def extract_text_tokens(self, tokens, grad_checkpointing=False, training=False):
        text_tower = getattr(self.backbone, "text", self.backbone)
        if hasattr(text_tower, "_embeds"):
            features, attn_mask = text_tower._embeds(tokens)
        else:
            transformer = text_tower.transformer
            cast_dtype = transformer.get_cast_dtype()
            features = text_tower.token_embedding(tokens).to(cast_dtype)
            features = features + text_tower.positional_embedding.to(cast_dtype)
            attn_mask = getattr(text_tower, "attn_mask", None)
        features, attention = self._run_transformer(
            text_tower.transformer,
            features,
            attn_mask=attn_mask,
            grad_checkpointing=grad_checkpointing,
            training=training,
        )
        if getattr(text_tower, "cls_emb", None) is not None:
            raise ValueError("Token extraction does not support appended text class tokens")
        features = text_tower.ln_final(features)
        projection = getattr(text_tower, "text_projection", None)
        if projection is None and text_tower is not self.backbone:
            projection = getattr(self.backbone, "text_projection", None)
        features = _project(features, projection)
        return features, attention

    def extract_backbone_tokens(self, images, tokens, grad_checkpointing=False, training=False):
        image_features, image_attention = self.extract_image_tokens(
            images, grad_checkpointing=grad_checkpointing, training=training
        )
        text_features, text_attention = self.extract_text_tokens(
            tokens, grad_checkpointing=grad_checkpointing, training=training
        )
        return image_features, image_attention, text_features, text_attention


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.output_dim = output_dim
        self.num_layers = num_layers
        hidden = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + hidden, hidden + [output_dim])
        )
        self.bns = nn.ModuleList(nn.BatchNorm1d(k) for k in hidden + [output_dim])

    def forward(self, features):
        batch, count, width = features.shape
        features = features.reshape(batch * count, width)
        for index, (bn, layer) in enumerate(zip(self.bns, self.layers)):
            features = layer(features)
            if index < self.num_layers - 1:
                features = F.relu(bn(features))
        return features.reshape(batch, count, self.output_dim)


def _variable_max_pool(features, lengths):
    positions = torch.arange(features.shape[1], device=features.device)[None, :]
    mask = positions < lengths.to(device=features.device)[:, None]
    return features.masked_fill(~mask[:, :, None], -torch.inf).max(dim=1).values


class TexualEmbeddingLayer(nn.Module):
    def __init__(self, input_dim=512, embed_dim=1024, ratio=0.3):
        super().__init__()
        self.embed_dim = embed_dim
        self.linear = nn.Linear(input_dim, embed_dim)
        self.mlp = MLP(input_dim, embed_dim // 2, embed_dim, 2)
        self.ratio = ratio

    def forward(self, features, text, attention):
        mask = (text != 0).to(dtype=features.dtype)
        lengths = mask.sum(dim=1).long() - 2
        count = features.shape[0]
        k = max(1, int((attention.size(1) - 2) * self.ratio))
        k = min(k, features.size(1))
        eos = text.argmax(dim=-1)
        row_attention = attention[torch.arange(count, device=features.device), eos].clone()
        row_attention[torch.arange(count, device=features.device), eos] = -1
        row_attention[:, 0] = -1
        row_attention = row_attention * mask
        selected = row_attention.topk(dim=-1, k=k).indices
        selected = selected.unsqueeze(-1).expand(count, k, features.size(2))
        features = torch.gather(features, dim=1, index=selected)
        features = _l2norm(features, dim=-1)
        dtype = self.linear.weight.dtype
        features = features.to(dtype=dtype)
        cap_emb = self.linear(features)
        features = self.mlp(features) + cap_emb
        lengths = lengths.clamp(min=1, max=k)
        return _variable_max_pool(features, lengths).float()


class VisualEmbeddingLayer(nn.Module):
    def __init__(self, input_dim=512, embed_dim=1024, ratio=0.3):
        super().__init__()
        self.embed_dim = embed_dim
        self.linear = nn.Linear(input_dim, embed_dim)
        self.ratio = ratio
        self.fc = nn.Linear(input_dim, embed_dim)
        self.mlp = MLP(input_dim, embed_dim // 2, embed_dim, 2)

    def forward(self, base_features, attention):
        count = base_features.size(0)
        k = max(1, int((attention.size(1) - 1) * self.ratio))
        k = min(k, max(base_features.size(1) - 1, 1))
        weights = attention.clone()
        weights[:, :, 0] = -1
        selected = weights[:, 0].topk(dim=-1, k=k).indices
        selected = selected.unsqueeze(-1).expand(count, k, base_features.size(2))
        features = torch.gather(base_features, dim=1, index=selected)
        features = _l2norm(features, dim=-1).to(dtype=self.fc.weight.dtype)
        features = self.mlp(features) + self.fc(features)
        lengths = torch.full((count,), k, device=features.device, dtype=torch.long)
        return _variable_max_pool(features, lengths).float()


def compute_sdm_per(scores, pid, logit_scale, epsilon=1e-8):
    batch_size = scores.shape[0]
    pid = pid.to(scores.device).reshape((batch_size, 1))
    labels = (pid - pid.t() == 0).to(dtype=scores.dtype)
    text_proj_image = logit_scale * scores
    image_proj_text = logit_scale * scores.t()
    labels_distribute = labels / labels.sum(dim=1)
    if label_smoothing > 0:
        labels_distribute = (1 - label_smoothing) * labels_distribute + label_smoothing / labels_distribute.shape[1]
    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_distribute + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_distribute + epsilon))
    return torch.sum(i2t_loss, dim=1) + torch.sum(t2i_loss, dim=1)


def compute_TRL_per(scores, pid, margin=0.2, tau=0.02):
    batch_size = scores.shape[0]
    pid = pid.to(scores.device).reshape((batch_size, 1))
    labels = (pid - pid.t() == 0).to(dtype=scores.dtype)
    mask = 1 - labels
    exp_scores = (scores / tau).exp()
    alpha_1 = (exp_scores * labels / (exp_scores * labels).sum(dim=1, keepdim=True)).detach()
    exp_scores_t = (scores.t() / tau).exp()
    alpha_2 = (exp_scores_t * labels / (exp_scores_t * labels).sum(dim=1, keepdim=True)).detach()
    pos_1 = (alpha_1 * scores).sum(dim=1)
    pos_2 = (alpha_2 * scores.t()).sum(dim=1)
    neg_1 = (mask * scores).max(dim=1).values
    neg_2 = (mask * scores.t()).max(dim=1).values
    return (margin + neg_1 - pos_1).clamp(min=0) + (margin + neg_2 - pos_2).clamp(min=0)


def compute_InfoNCE_per(scores, logit_scale):
    logits_per_image = logit_scale * scores
    logits_per_text = logits_per_image.t()
    p1 = F.softmax(logits_per_image, dim=1)
    p2 = F.softmax(logits_per_text, dim=1)
    return (-p1.diag().log() - p2.diag().log()) / 2


def compute_TAL_per(scores, pid, tau, margin):
    batch_size = scores.shape[0]
    pid = pid.to(scores.device).reshape((batch_size, 1))
    labels = (pid - pid.t() == 0).to(dtype=scores.dtype)
    mask = 1 - labels
    scaled = (scores / tau).exp()
    alpha_i2t = (scaled * labels / (scaled * labels).sum(dim=1, keepdim=True)).detach()
    scaled_t = (scores.t() / tau).exp()
    alpha_t2i = (scaled_t * labels / (scaled_t * labels).sum(dim=1, keepdim=True)).detach()
    loss_i2t = (
        -(alpha_i2t * scores).sum(dim=1)
        + tau * (scaled * mask).sum(dim=1).clamp(max=10e35).log()
        + margin
    ).clamp(min=0)
    loss_t2i = (
        -(alpha_t2i * scores.t()).sum(dim=1)
        + tau * (scaled_t * mask).sum(dim=1).clamp(max=10e35).log()
        + margin
    ).clamp(min=0)
    return loss_i2t + loss_t2i


def compute_per_loss(image_features, text_features, pid, tau=0.02, margin=0.2, loss_type="TAL", logit_scale=50):
    image_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=-1, keepdim=True)
    scores = text_norm @ image_norm.t()
    if "TAL" in loss_type:
        per_loss = compute_TAL_per(scores, pid, tau, margin=margin)
    elif "TRL" in loss_type:
        per_loss = compute_TRL_per(scores, pid, tau=tau, margin=margin)
    elif "InfoNCE" in loss_type:
        per_loss = compute_InfoNCE_per(scores, logit_scale)
    elif "SDM" in loss_type:
        per_loss = compute_sdm_per(scores, pid, logit_scale)
    else:
        raise ValueError(f"Unknown RDE loss type: {loss_type}")
    return per_loss, scores.diag()


def compute_rbs(i_feats, t_feats, i_tse_f, t_tse_f, pid, label_hat=None, tau=0.02, margin=0.1, loss_type="TAL", logit_scale=50):
    loss_bge, _ = compute_per_loss(i_feats, t_feats, pid, tau, margin, loss_type, logit_scale)
    loss_tse, _ = compute_per_loss(i_tse_f, t_tse_f, pid, tau, margin, loss_type, logit_scale)
    if label_hat is None:
        label_hat = torch.ones_like(loss_bge)
    else:
        label_hat = label_hat.to(device=loss_bge.device, dtype=loss_bge.dtype).reshape(-1)
    loss_bge = (label_hat * loss_bge).sum()
    loss_tse = (label_hat * loss_tse).sum()
    if loss_type in ("TAL", "TRL"):
        return loss_bge, loss_tse
    denom = label_hat.sum().clamp_min(torch.finfo(label_hat.dtype).eps)
    return loss_bge / denom, loss_tse / denom


def compute_sdm(image_fetures, text_fetures, pid, logit_scale, image_id=None, factor=0.3, epsilon=1e-8, label_smoothing=0.0):
    batch_size = image_fetures.shape[0]
    pid = pid.to(image_fetures.device).reshape((batch_size, 1))
    labels = (pid - pid.t() == 0).to(dtype=image_fetures.dtype)
    if image_id is not None:
        image_id = image_id.to(image_fetures.device).reshape((-1, 1))
        image_id_mask = (image_id - image_id.t() == 0).to(dtype=labels.dtype)
        labels = (labels - image_id_mask) * factor + image_id_mask
    image_norm = image_fetures / image_fetures.norm(dim=1, keepdim=True)
    text_norm = text_fetures / text_fetures.norm(dim=1, keepdim=True)
    text_proj_image = logit_scale * (text_norm @ image_norm.t())
    image_proj_text = logit_scale * (text_norm @ image_norm.t()).t()
    labels_distribute = labels / labels.sum(dim=1)
    if label_smoothing > 0:
        labels_distribute = (1 - label_smoothing) * labels_distribute + label_smoothing / labels_distribute.shape[1]
    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_distribute + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_distribute + epsilon))
    return torch.sum(i2t_loss, dim=1).mean() + torch.sum(t2i_loss, dim=1).mean()


def compute_itc(image_features, text_features, logit_scale):
    batch_size = image_features.shape[0]
    labels = torch.arange(batch_size, dtype=torch.int64, device=image_features.device)
    image_norm = image_features / image_features.norm(dim=-1, keepdim=True)
    text_norm = text_features / text_features.norm(dim=-1, keepdim=True)
    logits_per_image = logit_scale * image_norm @ text_norm.t()
    logits_per_text = logits_per_image.t()
    return (F.cross_entropy(logits_per_image, labels) + F.cross_entropy(logits_per_text, labels)) / 2


def compute_id(image_logits, text_logits, labels):
    return (F.cross_entropy(image_logits, labels.long()) + F.cross_entropy(text_logits, labels.long())) / 2


def compute_cmpm(image_embeddings, text_embeddings, labels, epsilon=1e-8):
    batch_size = image_embeddings.shape[0]
    labels = labels.to(image_embeddings.device).reshape((batch_size, 1))
    labels_mask = (labels - labels.t() == 0).to(dtype=image_embeddings.dtype)
    image_norm = image_embeddings / image_embeddings.norm(dim=1, keepdim=True)
    text_norm = text_embeddings / text_embeddings.norm(dim=1, keepdim=True)
    image_proj_text = image_embeddings @ text_norm.t()
    text_proj_image = text_embeddings @ image_norm.t()
    labels_mask_norm = labels_mask / labels_mask.norm(dim=1, keepdim=True)
    i2t_pred = F.softmax(image_proj_text, dim=1)
    i2t_loss = i2t_pred * (F.log_softmax(image_proj_text, dim=1) - torch.log(labels_mask_norm + epsilon))
    t2i_pred = F.softmax(text_proj_image, dim=1)
    t2i_loss = t2i_pred * (F.log_softmax(text_proj_image, dim=1) - torch.log(labels_mask_norm + epsilon))
    return torch.sum(i2t_loss, dim=1).mean() + torch.sum(t2i_loss, dim=1).mean()


def compute_mlm(scores, labels):
    if not torch.any(labels != 0):
        return scores.sum() * 0
    return F.cross_entropy(scores, labels, ignore_index=0)


def _method_configuration(method):
    parts = [part for part in method.replace("/", "+").replace("-", "+").replace("_", "+").split("+") if part]
    normalized = [part.upper() for part in parts]
    rde_types = {"TAL", "TRL", "INFONCE", "SDM"}
    if not normalized:
        raise ValueError("method must select RDE or IRRA")
    if normalized[0] == "RDE" or normalized[0] in rde_types:
        loss_type = next((part for part in normalized[1:] if part in rde_types), None)
        if normalized[0] in rde_types:
            loss_type = normalized[0]
        return "rde", loss_type or "TAL", set()
    if normalized[0] == "IRRA":
        tasks = {part.lower() for part in parts[1:] if part.lower() in {"itc", "sdm", "cmpm", "id", "mlm"}}
        if not tasks:
            tasks = {"sdm", "id", "mlm"}
        return "irra", "TAL", tasks
    if all(part.lower() in {"itc", "sdm", "cmpm", "id", "mlm"} for part in parts):
        return "irra", "TAL", {part.lower() for part in parts}
    raise ValueError(f"Unknown retrieval method: {method}")


class RetrievalModel(nn.Module):
    def __init__(self, backbone, method, num_classes, select_ratio=0.3, temperature=0.02, cmt_depth=4, id_loss_weight=1.0, mlm_loss_weight=1.0, grad_checkpointing=False):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < select_ratio <= 1:
            raise ValueError("select_ratio must be in (0, 1]")
        self.backbone = backbone
        self.token_extractor = OpenCLIPTokenExtractor(backbone)
        self.backbone.logit_scale.requires_grad_(False)
        self.method, self.loss_type, self.tasks = _method_configuration(str(method))
        self.num_classes = num_classes
        self.select_ratio = select_ratio
        self.id_loss_weight = id_loss_weight
        self.mlm_loss_weight = mlm_loss_weight
        self.grad_checkpointing = grad_checkpointing
        self.register_buffer("logit_scale", torch.tensor(1.0 / temperature, dtype=torch.float32))
        if self.method == "rde":
            embed_dim = self._embed_dim()
            self.visul_emb_layer = VisualEmbeddingLayer(embed_dim, ratio=select_ratio)
            self.texual_emb_layer = TexualEmbeddingLayer(embed_dim, ratio=select_ratio)
        else:
            self._init_irra_heads(cmt_depth)

    def _embed_dim(self):
        visual = getattr(self.backbone, "visual", None)
        if visual is not None and getattr(visual, "output_dim", None) is not None:
            return visual.output_dim
        projection = getattr(self.backbone, "text_projection", None)
        if projection is None:
            text = getattr(self.backbone, "text", None)
            projection = getattr(text, "text_projection", None)
        if isinstance(projection, nn.Linear):
            return projection.out_features
        if projection is not None:
            return projection.shape[-1]
        raise ValueError("Could not infer the OpenCLIP embedding dimension")

    def _init_irra_heads(self, cmt_depth):
        self.embed_dim = self._embed_dim()
        if "id" in self.tasks:
            self.classifier = nn.Linear(self.embed_dim, self.num_classes)
            nn.init.normal_(self.classifier.weight, std=0.001)
            nn.init.constant_(self.classifier.bias, 0.0)
        if "mlm" in self.tasks:
            heads = self.embed_dim // 64
            if heads < 1:
                raise ValueError("IRRA MLM requires an embedding dimension of at least 64")
            self.cross_attn = nn.MultiheadAttention(self.embed_dim, heads, batch_first=True)
            self.cross_modal_transformer = Transformer(
                width=self.embed_dim,
                layers=cmt_depth,
                heads=heads,
                act_layer=QuickGELU,
                norm_layer=LayerNormFp32,
                batch_first=True,
            )
            self.cross_modal_transformer.grad_checkpointing = self.grad_checkpointing
            scale = self.cross_modal_transformer.width ** -0.5
            proj_std = scale * ((2 * self.cross_modal_transformer.layers) ** -0.5)
            attn_std = scale
            fc_std = (2 * self.cross_modal_transformer.width) ** -0.5
            self.ln_pre_t = LayerNormFp32(self.embed_dim)
            self.ln_pre_i = LayerNormFp32(self.embed_dim)
            self.ln_post = LayerNormFp32(self.embed_dim)
            for block in self.cross_modal_transformer.resblocks:
                nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
                nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
                nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
                nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
            nn.init.normal_(self.cross_attn.in_proj_weight, std=attn_std)
            nn.init.normal_(self.cross_attn.out_proj.weight, std=proj_std)
            vocab_size = getattr(self.backbone, "vocab_size", None)
            if vocab_size is None:
                vocab_size = getattr(getattr(self.backbone, "text", None), "vocab_size", None)
            if vocab_size is None:
                raise ValueError("Could not infer the OpenCLIP vocabulary size")
            self.vocab_size = vocab_size
            self.mlm_head = nn.Sequential(
                OrderedDict(
                    [
                        ("dense", nn.Linear(self.embed_dim, self.embed_dim)),
                        ("gelu", QuickGELU()),
                        ("ln", LayerNormFp32(self.embed_dim)),
                        ("fc", nn.Linear(self.embed_dim, self.vocab_size)),
                    ]
                )
            )
            nn.init.normal_(self.mlm_head.dense.weight, std=fc_std)
            nn.init.normal_(self.mlm_head.fc.weight, std=proj_std)

    def _checkpointing(self):
        return self.grad_checkpointing and self.training

    def extract_image_tokens(self, images):
        return self.token_extractor.extract_image_tokens(
            images,
            grad_checkpointing=self.grad_checkpointing,
            training=self.training,
        )

    def extract_text_tokens(self, tokens):
        return self.token_extractor.extract_text_tokens(
            tokens,
            grad_checkpointing=self.grad_checkpointing,
            training=self.training,
        )

    def extract_backbone_tokens(self, images, tokens):
        return self.token_extractor.extract_backbone_tokens(
            images,
            tokens,
            grad_checkpointing=self.grad_checkpointing,
            training=self.training,
        )

    def encode_image(self, images):
        features, attention = self.extract_image_tokens(images)
        bge = features[:, 0].float()
        tse = self.visul_emb_layer(features, attention) if self.method == "rde" else None
        return bge, tse

    def encode_text(self, tokens):
        features, attention = self.extract_text_tokens(tokens)
        positions = tokens.argmax(dim=-1)
        bge = features[torch.arange(features.shape[0], device=features.device), positions].float()
        tse = self.texual_emb_layer(features, tokens, attention) if self.method == "rde" else None
        return bge, tse

    def _cross_former(self, text_features, image_features):
        dtype = self.cross_attn.in_proj_weight.dtype
        query = self.ln_pre_t(text_features.to(dtype=dtype))
        key = self.ln_pre_i(image_features.to(dtype=dtype))
        cross = self.cross_attn(query, key, key, need_weights=False)[0]
        cross = self.cross_modal_transformer(cross)
        return self.ln_post(cross)

    def _batch_value(self, batch, primary, alternate=None):
        if primary in batch:
            return batch[primary]
        if alternate is not None and alternate in batch:
            return batch[alternate]
        raise KeyError(primary)

    def _rde_label_hat(self, batch, label_hat, batch_size, device, dtype):
        weights = label_hat if label_hat is not None else batch.get("label_hat")
        if weights is None:
            return torch.ones(batch_size, device=device, dtype=dtype)
        weights = torch.as_tensor(weights, device=device, dtype=dtype).reshape(-1)
        if weights.numel() != batch_size:
            indices = batch.get("index")
            if indices is None:
                raise ValueError("label_hat must have one value per batch item or require batch['index']")
            indices = torch.as_tensor(indices, device=device, dtype=torch.long).reshape(-1)
            if indices.numel() != batch_size or (indices.numel() and indices.max() >= weights.numel()):
                raise ValueError("batch['index'] cannot index label_hat")
            weights = weights[indices]
        return weights

    def forward(self, batch, label_hat=None):
        images = self._batch_value(batch, "image", "images")
        captions = self._batch_value(batch, "caption", "caption_ids")
        pids = self._batch_value(batch, "pid", "pids").long()
        image_features, image_attention, text_features, text_attention = self.extract_backbone_tokens(images, captions)
        image_bge = image_features[:, 0].float()
        text_positions = captions.argmax(dim=-1)
        text_bge = text_features[
            torch.arange(text_features.shape[0], device=text_features.device), text_positions
        ].float()
        ret = {"temperature": self.logit_scale.reciprocal()}
        if self.method == "rde":
            image_tse = self.visul_emb_layer(image_features, image_attention)
            text_tse = self.texual_emb_layer(text_features, captions, text_attention)
            weights = self._rde_label_hat(
                batch, label_hat, image_bge.shape[0], image_bge.device, image_bge.dtype
            )
            with torch.autocast(device_type=image_bge.device.type, enabled=False):
                loss_bge, loss_tse = compute_rbs(
                    image_bge.float(), text_bge.float(), image_tse.float(), text_tse.float(), pids,
                    label_hat=weights, tau=0.015, margin=0.1,
                    loss_type=self.loss_type, logit_scale=self.logit_scale,
                )
            ret.update({"bge_loss": loss_bge, "tse_loss": loss_tse})
            return ret
        if "itc" in self.tasks:
            ret["itc_loss"] = compute_itc(image_bge, text_bge, self.logit_scale)
        if "sdm" in self.tasks:
            with torch.autocast(device_type=image_bge.device.type, enabled=False):
                ret["sdm_loss"] = compute_sdm(image_bge.float(), text_bge.float(), pids, self.logit_scale)
        if "cmpm" in self.tasks:
            ret["cmpm_loss"] = compute_cmpm(image_bge, text_bge, pids)
        if "id" in self.tasks:
            image_logits = self.classifier(image_bge.to(dtype=self.classifier.weight.dtype)).float()
            text_logits = self.classifier(text_bge.to(dtype=self.classifier.weight.dtype)).float()
            ret["id_loss"] = compute_id(image_logits, text_logits, pids) * self.id_loss_weight
            ret["img_acc"] = (image_logits.argmax(dim=1) == pids).float().mean()
            ret["txt_acc"] = (text_logits.argmax(dim=1) == pids).float().mean()
        if "mlm" in self.tasks and "mlm_ids" in batch and "mlm_labels" in batch:
            mlm_ids = batch["mlm_ids"]
            mlm_labels = batch["mlm_labels"].reshape(-1).long()
            mlm_features, _ = self.extract_text_tokens(mlm_ids)
            cross_features = self._cross_former(mlm_features, image_features)
            scores = self.mlm_head(cross_features).float().reshape(-1, self.vocab_size)
            ret["mlm_loss"] = compute_mlm(scores, mlm_labels) * self.mlm_loss_weight
            selected = mlm_labels != 0
            if selected.any():
                ret["mlm_acc"] = (scores.argmax(dim=1)[selected] == mlm_labels[selected]).float().mean()
            else:
                ret["mlm_acc"] = scores.new_zeros(())
        return ret


__all__ = [
    "OpenCLIPTokenExtractor",
    "RetrievalModel",
    "VisualEmbeddingLayer",
    "TexualEmbeddingLayer",
    "compute_TAL_per",
    "compute_rbs",
    "compute_sdm",
    "compute_sdm_per",
    "compute_TRL_per",
    "compute_InfoNCE_per",
    "compute_per_loss",
    "compute_itc",
    "compute_id",
    "compute_cmpm",
    "compute_mlm",
]
