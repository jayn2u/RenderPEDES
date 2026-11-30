import json
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from renderpedes import cli
from renderpedes.train.sampling import SourceRatioSampler, caption_sources, parse_source_ratio, source_of, source_weights
from renderpedes.train.subset import load_training_split

P6_COUNTS = ["synth"] * 38400 + ["gen"] * 16200


def test_parse_source_ratio():
    assert parse_source_ratio("synth=1,gen=2") == {"synth": Fraction(1), "gen": Fraction(2)}
    assert parse_source_ratio(" a = 1/3 , b=0.5") == {"a": Fraction(1, 3), "b": Fraction(1, 2)}


@pytest.mark.parametrize("text", ["synth=1,synth=2", "synth=0,gen=1", "synth=-1,gen=1", "synth,gen=1", "=1,gen=1", "synth=x,gen=1", "synth=1/0,gen=1", ""])
def test_parse_source_ratio_rejects(text):
    with pytest.raises(ValueError):
        parse_source_ratio(text)


def test_source_of():
    assert source_of("synth/a/b.jpg") == "synth"
    assert source_of("gen/x.png") == "gen"
    for path in ("x.png", "/abs/x.png", "../x.png"):
        with pytest.raises(ValueError):
            source_of(path)


def test_caption_sources_follow_caption_images():
    split = SimpleNamespace(images=["synth/a.jpg", "gen/b.png"], caption_images=[0, 0, 1])
    assert caption_sources(split) == ["synth", "synth", "gen"]


def test_exact_p9a_weights_on_the_p6_mix_counts():
    weights, report = source_weights(P6_COUNTS, parse_source_ratio("synth=1,gen=2"))
    assert report["unit"] == "caption" and report["replacement"] is True and report["num_samples"] == 54600
    assert report["counts"] == {"gen": 16200, "synth": 38400}
    assert report["natural_share"] == {"gen": "27/91", "synth": "64/91"}
    assert report["target_share"] == {"gen": "2/3", "synth": "1/3"}
    assert report["per_sample_weight"] == {"gen": "1/24300", "synth": "1/115200"}
    assert report["relative_weight"] == {"gen": "128/27", "synth": "1"}
    assert weights[0] == 1 / 115200 and weights[-1] == 1 / 24300
    assert sum(weights[:38400]) == pytest.approx(1 / 3) and sum(weights[38400:]) == pytest.approx(2 / 3)


def test_source_weights_require_matching_sources():
    with pytest.raises(ValueError, match="do not match"):
        source_weights(["synth", "gen", "other"], parse_source_ratio("synth=1,gen=2"))
    with pytest.raises(ValueError, match="do not match"):
        source_weights(["synth", "synth"], parse_source_ratio("synth=1,gen=2"))


def test_sampler_is_deterministic_per_seed_and_epoch_and_hits_the_target_share():
    sources = ["synth"] * 640 + ["gen"] * 270
    weights, _ = source_weights(sources, parse_source_ratio("synth=1,gen=2"))
    sampler = SourceRatioSampler(weights, len(weights), seed=1)
    first = list(sampler)
    assert len(first) == len(sampler) == 910 and first == list(sampler)
    sampler.set_epoch(1)
    second = list(sampler)
    assert second != first
    assert list(SourceRatioSampler(weights, len(weights), seed=1)) == first
    assert list(SourceRatioSampler(weights, len(weights), seed=2)) != first
    draws = []
    for epoch in range(20):
        sampler.set_epoch(epoch)
        draws.extend(sampler)
    share = sum(sources[index] == "gen" for index in draws) / len(draws)
    assert share == pytest.approx(2 / 3, abs=0.01)
    with pytest.raises(ValueError):
        SourceRatioSampler(weights, 0, seed=0)


def test_cli_parses_the_source_ratio(monkeypatch):
    monkeypatch.setattr(cli, "cmd_finetune", cli._train_config)
    assert cli.main(["finetune"]).train_source_ratio is None
    assert cli.main(["finetune", "--train-source-ratio", "synth=1,gen=2"]).train_source_ratio == "synth=1,gen=2"


def test_cli_parses_the_train_num_samples(monkeypatch):
    monkeypatch.setattr(cli, "cmd_finetune", cli._train_config)
    assert cli.main(["finetune"]).train_num_samples is None
    assert cli.main(["finetune", "--train-source-ratio", "synth=1,gen=2", "--train-num-samples", "54600"]).train_num_samples == 54600


P9_DRAWS = {
    ("synth=1,gen=2", 0): "d1a938c396aeb80b01d0d60df9ec34234a5a2f1f1c9657523f2a45daebd06c86",
    ("synth=1,gen=2", 1): "71c875a938ca45c7950d1714db2fa4591b2757e26badc07c55480ddda2a9bd5b",
    ("synth=1,gen=2", 2): "244c0c793431a729a7f33b7508a995d537a878a820195506d5d1ab8a41b5f5a3",
    ("synth=1,gen=4", 0): "ff5256c7472c26f139ba34132c457654ee98b78cba4a5ae5c3d8c3c40b8989bb",
    ("synth=1,gen=4", 1): "a18c8eeda1877a90ef02f46a50697c8712ccfbce8fa4c28619e135f1ee6cb43e",
    ("synth=1,gen=4", 2): "e1c37b6abc2abb214e02e1520fa5359d06dfc5451c251060cdbc4b65eacc1dc4",
}


def draws_sha256(sampler, epochs=(0, 1)):
    import hashlib

    import numpy as np

    out = []
    for epoch in epochs:
        sampler.set_epoch(epoch)
        out += list(sampler)
    return hashlib.sha256(np.asarray(out, dtype=np.int64).tobytes()).hexdigest()


@pytest.mark.parametrize("ratio,seed", sorted(P9_DRAWS))
def test_default_draws_match_p9a_and_p9c_byte_for_byte(ratio, seed):
    weights, report = source_weights(["synth"] * 38400 + ["gen"] * 16200, parse_source_ratio(ratio))
    assert report["num_samples"] == 54600
    assert draws_sha256(SourceRatioSampler(weights, len(weights), seed)) == P9_DRAWS[(ratio, seed)]


def test_train_num_samples_is_respected():
    weights, _ = source_weights(["synth"] * 38400 + ["gen"] * 32400, parse_source_ratio("synth=1,gen=2"))
    sampler = SourceRatioSampler(weights, 54600, seed=0)
    draws = list(sampler)
    assert len(sampler) == 54600 and len(draws) == 54600 and max(draws) < len(weights)
    assert len(weights) // 64 == 1106 and len(draws) // 64 == 853


def test_cpu_finetune_passes_train_num_samples(mixed, tmp_path, monkeypatch):
    from renderpedes.train import engine
    from test_finetune_resume import TinyCLIP, tokenize

    monkeypatch.setattr(engine, "build_model", lambda config: (TinyCLIP(), tokenize))
    built = []

    class Capture(SourceRatioSampler):
        def __init__(self, weights, num_samples, seed):
            built.append((len(weights), num_samples))
            super().__init__(weights, num_samples, seed)

    monkeypatch.setattr(engine, "SourceRatioSampler", Capture)
    default = replace(tiny_config(engine, mixed, tmp_path, train_source_ratio="synth=1,gen=2"), run_dir=tmp_path / "default")
    engine.finetune(default, no_wandb=True)
    explicit = replace(tiny_config(engine, mixed, tmp_path, train_source_ratio="synth=1,gen=2", train_num_samples=20), run_dir=tmp_path / "explicit")
    engine.finetune(explicit, no_wandb=True)
    assert built == [(48, 48), (48, 20)]
    assert json.loads((tmp_path / "default" / "config.json").read_text())["train_sampler"]["num_samples"] == 48
    saved = json.loads((tmp_path / "explicit" / "config.json").read_text())
    assert saved["train_num_samples"] == 20 and saved["train_sampler"]["num_samples"] == 20


def test_train_num_samples_needs_a_ratio_and_a_positive_value(mixed, tmp_path):
    from renderpedes.train import engine

    with pytest.raises(ValueError, match="requires train_source_ratio"):
        engine.finetune(tiny_config(engine, mixed, tmp_path, train_num_samples=20), no_wandb=True)
    with pytest.raises(ValueError, match="must be positive"):
        engine.finetune(tiny_config(engine, mixed, tmp_path, train_source_ratio="synth=1,gen=2", train_num_samples=0), no_wandb=True)


@pytest.fixture
def mixed(tmp_path):
    from PIL import Image

    records = []
    for split in ("train", "val", "test"):
        for pid in range(12):
            source = "synth" if pid < 8 else "gen"
            for image in range(2):
                path = f"{source}/{split}-{pid}-{image}.png"
                records.append({"id": pid, "split": split, "file_path": path, "captions": [f"{path}-p0", f"{path}-p1"]})
                (tmp_path / source).mkdir(exist_ok=True)
                Image.new("RGB", (16, 32), (20, 30, 40)).save(tmp_path / path)
    annotation = tmp_path / "records.json"
    annotation.write_text(json.dumps(records))
    return annotation


def tiny_config(engine, annotation, tmp_path, **extra):
    return engine.Config(annotation, tmp_path, tmp_path / "run", height=32, width=16, batch_size=4, eval_batch_size=48, workers=0,
                         epochs=2, device="cpu", amp=False, **extra)


def test_cpu_finetune_samples_by_source_and_records_the_weights(mixed, tmp_path, monkeypatch):
    from renderpedes.train import engine
    from test_finetune_resume import TinyCLIP, tokenize

    monkeypatch.setattr(engine, "build_model", lambda config: (TinyCLIP(), tokenize))
    epochs = []

    class Recording(SourceRatioSampler):
        def set_epoch(self, epoch):
            epochs.append(epoch)
            super().set_epoch(epoch)

    monkeypatch.setattr(engine, "SourceRatioSampler", Recording)
    config = tiny_config(engine, mixed, tmp_path, train_source_ratio="synth=1,gen=2")
    results = engine.finetune(config, no_wandb=True)
    train, _ = load_training_split(mixed)
    _, expected = source_weights(caption_sources(train), parse_source_ratio("synth=1,gen=2"))
    assert expected["counts"] == {"gen": 16, "synth": 32}
    assert epochs == [0, 1]
    saved = json.loads((config.run_dir / "config.json").read_text())
    assert saved["train_source_ratio"] == "synth=1,gen=2" and saved["train_sampler"] == expected
    assert json.loads((config.run_dir / "results.json").read_text())["train_sampler"] == expected
    assert results["train_sampler"] == expected
    resumed = tiny_config(engine, mixed, tmp_path, resume=config.run_dir / "last.pt")
    with pytest.raises(ValueError, match="train_source_ratio"):
        engine.finetune(resumed, no_wandb=True)


def test_cpu_finetune_default_keeps_shuffle_and_records_no_sampler(mixed, tmp_path, monkeypatch):
    from renderpedes.train import engine
    from test_finetune_resume import TinyCLIP, tokenize

    monkeypatch.setattr(engine, "build_model", lambda config: (TinyCLIP(), tokenize))
    seen = []
    original = engine.DataLoader

    def loader(*args, **kwargs):
        seen.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "DataLoader", loader)
    config = tiny_config(engine, mixed, tmp_path)
    results = engine.finetune(config, no_wandb=True)
    train_loaders = [kwargs for kwargs in seen if "sampler" in kwargs]
    assert len(train_loaders) == 1 and train_loaders[0]["shuffle"] is True and train_loaders[0]["sampler"] is None
    assert "train_sampler" not in results
    assert json.loads((config.run_dir / "config.json").read_text())["train_sampler"] is None


def test_cpu_finetune_rejects_a_bad_ratio_before_training(mixed, tmp_path, monkeypatch):
    from renderpedes.train import engine

    monkeypatch.setattr(engine, "build_model", lambda config: pytest.fail("model built for a bad ratio"))
    with pytest.raises(ValueError):
        engine.finetune(tiny_config(engine, mixed, tmp_path, train_source_ratio="synth=0,gen=1"), no_wandb=True)
