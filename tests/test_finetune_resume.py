import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from renderpedes.cli import main
from renderpedes.train import engine


class TinyCLIP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.image = torch.nn.Linear(3, 4)
        self.text = torch.nn.Linear(2, 4)
        self.logit_scale = torch.nn.Parameter(torch.tensor(1.0))

    def encode_image(self, pixels):
        return self.image(pixels.mean(dim=(2, 3)))

    def encode_text(self, tokens):
        return self.text(tokens.float())


def tokenize(captions):
    return torch.tensor([[len(caption), sum(map(ord, caption)) % 7] for caption in captions])


def tiny_annotations(tmp_path):
    annotations = tmp_path / "annotations.json"
    records = []
    for split in ("train", "val", "test"):
        for pid in range(4):
            name = f"{split}_{pid}.jpg"
            Image.new("RGB", (16, 32), (pid * 50, 20, 30)).save(tmp_path / name)
            records.append({"split": split, "id": pid, "file_path": name, "captions": [f"person {pid}", f"caption number {pid}"]})
    annotations.write_text(json.dumps(records))
    return annotations


def tiny_config(tmp_path, run_dir, **overrides):
    options = {"height": 32, "width": 16, "batch_size": 4, "eval_batch_size": 4, "workers": 0, "epochs": 3, "device": "cpu", "amp": False, "early_stop_patience": 0}
    return engine.Config(tiny_annotations(tmp_path), tmp_path, run_dir, **{**options, **overrides})


def test_finetune_cpu_resume_matches_uninterrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "build_model", lambda config: (TinyCLIP(), tokenize))
    config = tiny_config(tmp_path, tmp_path / "baseline")
    baseline = engine.finetune(config, no_wandb=True)
    assert baseline["init_checkpoint"] is None
    expected = torch.load(config.run_dir / "last.pt", weights_only=False)
    original_save = torch.save
    interrupted = replace(config, run_dir=tmp_path / "interrupted")

    def save(obj, path, *args, **kwargs):
        original_save(obj, path, *args, **kwargs)
        if Path(path).name == "last.pt" and obj["epoch"] == 0:
            raise InterruptedError("simulated interruption")

    monkeypatch.setattr(torch, "save", save)
    with pytest.raises(InterruptedError):
        engine.finetune(interrupted, no_wandb=True)
    monkeypatch.setattr(torch, "save", original_save)
    resumed = engine.finetune(replace(interrupted, resume=interrupted.run_dir / "last.pt"), no_wandb=True)
    actual = torch.load(interrupted.run_dir / "last.pt", weights_only=False)
    assert resumed == baseline
    assert actual["epoch"] == expected["epoch"] == 2
    assert actual["step"] == expected["step"]
    for key, value in expected["model"].items():
        torch.testing.assert_close(actual["model"][key], value, rtol=0, atol=0)


def test_finetune_resume_cli_resolves_last(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(engine, "finetune", lambda config, **kwargs: calls.append(config))
    assert main(["finetune", "--run-dir", str(tmp_path), "--resume"]) == 0
    assert calls[0].resume == tmp_path / "last.pt"


@pytest.mark.parametrize("key,value", [("dataset", "rstpreid"), ("data_root", "/other"), ("init_checkpoint", "/other.pt"), ("seed", 9), ("lr", 0.5)])
def test_resume_rejects_changed_invocation_before_model_or_writes(tmp_path, monkeypatch, key, value):
    from dataclasses import asdict

    config = engine.Config(tmp_path / "ann.json", tmp_path, tmp_path / "run", data_root=tmp_path / "data", init_checkpoint=tmp_path / "init.pt", device="cpu")
    saved = json.loads(json.dumps(asdict(config), default=str))
    saved[key] = value
    checkpoint = tmp_path / "last.pt"
    torch.save({"config": saved}, checkpoint)
    monkeypatch.setattr(engine, "build_model", lambda config: pytest.fail("Must validate before building model"))
    with pytest.raises(ValueError, match=f"Resume config mismatch: {key}"):
        engine._finetune(replace(config, resume=checkpoint), None)
    assert not config.run_dir.exists()


def test_finetune_seeds_python_numpy_and_torch_before_model(tmp_path, monkeypatch):
    import random
    import numpy as np

    config = engine.Config(tmp_path / "ann.json", tmp_path, tmp_path / "run", seed=123, device="cpu")
    expected_python = random.Random(123).random()
    expected_numpy = np.random.RandomState(123).random_sample()
    expected_torch = torch.rand(1, generator=torch.Generator().manual_seed(123))
    monkeypatch.setattr(engine, "has_split", lambda *args: True)

    def build(config):
        assert random.random() == expected_python
        assert np.random.random() == expected_numpy
        torch.testing.assert_close(torch.rand(1), expected_torch, rtol=0, atol=0)
        raise InterruptedError("seeds verified")

    monkeypatch.setattr(engine, "build_model", build)
    with pytest.raises(InterruptedError, match="seeds verified"):
        engine._finetune(config, None)


def test_finetune_records_init_checkpoint_sha(tmp_path, monkeypatch):
    from renderpedes.gen.fingerprint import sha256_file

    monkeypatch.setattr(engine, "build_model", lambda config: (TinyCLIP(), tokenize))
    init = tmp_path / "init.pt"
    torch.manual_seed(7)
    torch.save({"model": TinyCLIP().state_dict()}, init)
    config = tiny_config(tmp_path, tmp_path / "run", init_checkpoint=init, epochs=1)
    results = engine.finetune(config, no_wandb=True)
    expected = {"path": str(init), "sha256": sha256_file(init)}
    assert results["init_checkpoint"] == expected
    assert json.loads((config.run_dir / "results.json").read_text())["init_checkpoint"] == expected
    assert torch.load(config.run_dir / "last.pt", weights_only=False)["results"]["init_checkpoint"] == expected
    entries = [json.loads(line) for line in (config.run_dir / "log.jsonl").read_text().splitlines()]
    assert {"stage": "initialization", "checkpoint": str(init), "sha256": expected["sha256"], "weights_only": True} in entries


def test_resume_rejects_changed_init_checkpoint_sha(tmp_path, monkeypatch):
    from dataclasses import asdict

    init = tmp_path / "init.pt"
    torch.save({"model": TinyCLIP().state_dict()}, init)
    config = engine.Config(tmp_path / "ann.json", tmp_path, tmp_path / "run", init_checkpoint=init, device="cpu")
    saved = json.loads(json.dumps(asdict(config), default=str))
    checkpoint = tmp_path / "last.pt"
    torch.save({"config": saved, "results": {"init_checkpoint": {"path": str(init), "sha256": "0" * 64}}}, checkpoint)
    monkeypatch.setattr(engine, "build_model", lambda config: pytest.fail("Must validate before building model"))
    with pytest.raises(ValueError, match="Resume config mismatch: init_checkpoint_sha256"):
        engine._finetune(replace(config, resume=checkpoint), None)
    assert not config.run_dir.exists()


def test_evaluate_checkpoint_records_checkpoint_sha(tmp_path, monkeypatch):
    from renderpedes.gen.fingerprint import sha256_file

    monkeypatch.setattr(engine, "build_model", lambda config: (TinyCLIP(), tokenize))
    monkeypatch.setattr(engine, "evaluate", lambda model, tokenizer, config, split: {"R@1": 1.0})
    weights = tmp_path / "best.pt"
    torch.save({"model": TinyCLIP().state_dict()}, weights)
    config = engine.Config(tmp_path / "ann.json", tmp_path, tmp_path / "run", device="cpu")
    result = engine.evaluate_checkpoint(config, weights, "test", no_wandb=True)
    assert result["checkpoint"] == {"path": str(weights), "sha256": sha256_file(weights)}
    assert result["R@1"] == 1.0
    assert engine.evaluate_checkpoint(config, None, "test", no_wandb=True)["checkpoint"] is None
