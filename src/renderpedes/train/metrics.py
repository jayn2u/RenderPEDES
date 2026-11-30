from __future__ import annotations

import torch


def retrieval_metrics(similarity: torch.Tensor, query_pids: torch.Tensor, gallery_pids: torch.Tensor, ks=(1, 5, 10)) -> dict[str, float]:
    order = similarity.argsort(dim=1, descending=True)
    matches = (gallery_pids[order] == query_pids[:, None]).float()
    results = {}
    for k in ks:
        results[f"R@{k}"] = 100.0 * (matches[:, :k].sum(dim=1) > 0).float().mean().item()
    hits = matches.cumsum(dim=1)
    ranks = torch.arange(1, matches.shape[1] + 1, dtype=torch.float32)
    precision = hits / ranks
    relevant = matches.sum(dim=1).clamp(min=1)
    results["mAP"] = 100.0 * ((precision * matches).sum(dim=1) / relevant).mean().item()
    last = (matches * ranks).amax(dim=1).clamp(min=1)
    results["mINP"] = 100.0 * (matches.sum(dim=1) / last).mean().item()
    return results
