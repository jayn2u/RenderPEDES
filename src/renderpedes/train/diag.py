from __future__ import annotations

import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .data import load_split, resolve_dataset

DIAG_GROUP = "diag-transfer"
DIAG_TARGETS = (
    ("diag_cuhk_val", "cuhk-pedes", "val"),
    ("diag_rstpreid_val", "rstpreid", "val"),
    ("diag_icfg_test", "icfg-pedes", "test"),
)
DIAG_METRICS = ("R@1", "R@5", "R@10", "mAP")
DIAG_MEAN = "diag_real_mean"
DIAG_VAL_MEAN = "diag_real_val_mean"
DIAG_SELECT = (DIAG_MEAN, "R@1")


def official_split(dataset, data_root, split):
    annotations, image_root, image_key = resolve_dataset(dataset, Path(data_root), Path(), Path())
    return load_split(annotations, split, image_key, image_root=image_root), image_root, annotations, image_key


@contextmanager
def preserved_rng(device):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = [torch.device(device)] if torch.device(device).type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _mean(results, keys):
    return {metric: sum(results[key][metric] for key in keys) / len(keys) for metric in DIAG_METRICS}


def run_diag(evaluate_one, device):
    started = time.perf_counter()
    with preserved_rng(device):
        results = {key: evaluate_one(dataset, split) for key, dataset, split in DIAG_TARGETS}
    results[DIAG_MEAN] = _mean(results, [key for key, _, _ in DIAG_TARGETS])
    results[DIAG_VAL_MEAN] = _mean(results, [key for key, _, split in DIAG_TARGETS if split == "val"])
    return results, time.perf_counter() - started


def diag_score(results):
    return results[DIAG_SELECT[0]][DIAG_SELECT[1]]


def diag_metrics(results):
    return {f"{key}/{metric}": value for key, metrics in results.items() for metric, value in metrics.items() if isinstance(value, (int, float))}


def diag_entry(epoch, results, seconds, real_best, real_best_epoch):
    return {
        "stage": "diag", "epoch": epoch, "diag": results, "diag_seconds": seconds,
        "real_best_metric": "/".join(DIAG_SELECT), "real_best": real_best, "real_best_epoch": real_best_epoch,
    }
