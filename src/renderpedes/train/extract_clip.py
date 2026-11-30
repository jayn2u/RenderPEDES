import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import torch

from .engine import Config, build_model, load_model_weights


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(args):
    source = Path(args.source)
    target = Path(args.target)
    report_path = target.with_suffix(".extract.json")
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    if report_path.exists():
        raise FileExistsError(f"{report_path} already exists")

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must be a mapping")
    source_method = checkpoint.get("method")
    if source_method not in {"rde", "irra"}:
        raise ValueError(f"expected an rde or irra checkpoint, got {source_method}")
    if "model" not in checkpoint or not isinstance(checkpoint["model"], Mapping):
        raise ValueError("checkpoint must contain a model state mapping")
    if "epoch" not in checkpoint:
        raise ValueError("checkpoint must contain an epoch")

    state = checkpoint["model"]
    if any(not isinstance(key, str) for key in state):
        raise ValueError("checkpoint model keys must be strings")
    prefix = "backbone."
    clip_state = {
        key[len(prefix):]: value.detach().cpu().clone().contiguous()
        for key, value in state.items()
        if key.startswith(prefix) and isinstance(value, torch.Tensor)
    }
    non_tensor_keys = sorted(
        key for key, value in state.items() if key.startswith(prefix) and not isinstance(value, torch.Tensor)
    )
    if non_tensor_keys:
        raise ValueError(f"backbone entries must be tensors: {non_tensor_keys}")
    dropped_top_level_modules = sorted({
        key.split(".", 1)[0] for key in state if not key.startswith(prefix)
    })

    config = Config(
        annotations=Path("unused"),
        image_root=Path("unused"),
        run_dir=Path("unused"),
        pretrained=None,
        device="cpu",
    )
    model, _ = build_model(config)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(clip_state))
    unexpected = sorted(set(clip_state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"missing={missing} unexpected={unexpected}")
    for key, value in expected.items():
        if value.shape != clip_state[key].shape:
            raise ValueError(
                f"shape mismatch {key}: {tuple(clip_state[key].shape)} vs {tuple(value.shape)}"
            )

    target.parent.mkdir(parents=True, exist_ok=True)
    target_created = False
    report_created = False
    try:
        with target.open("xb") as handle:
            target_created = True
            torch.save({
                "model": clip_state,
                "epoch": int(checkpoint["epoch"]),
                "source": str(source),
                "source_method": source_method,
            }, handle)
        reloaded_model, _ = build_model(config)
        load_model_weights(reloaded_model, target)
        reloaded = reloaded_model.state_dict()
        differences = [
            float((reloaded[key].to(torch.float64) - clip_state[key].to(torch.float64)).abs().max())
            if reloaded[key].numel() else 0.0
            for key in reloaded
        ]
        max_diff = max(differences, default=0.0)
        if max_diff != 0.0:
            raise RuntimeError(f"checkpoint reload changed backbone weights: max_abs_diff={max_diff}")

        target_sha256 = _sha256(target)
        report = {
            "target": str(target),
            "sha256": target_sha256,
            "target_sha256": target_sha256,
            "source": str(source),
            "source_sha256": _sha256(source),
            "source_method": source_method,
            "epoch": int(checkpoint["epoch"]),
            "kept_key_count": len(clip_state),
            "dropped_top_level_modules": dropped_top_level_modules,
            "max_abs_diff_after_reload": max_diff,
        }
        with report_path.open("x") as handle:
            report_created = True
            json.dump(report, handle, indent=2)
            handle.write("\n")
    except BaseException:
        if report_created:
            report_path.unlink(missing_ok=True)
        if target_created:
            target.unlink(missing_ok=True)
        raise

    print(json.dumps(report, indent=2))
    return 0
