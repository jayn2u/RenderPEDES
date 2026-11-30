"""Train the pinned RaSa implementation on RenderPEDES synthetic data."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def materialize_rows(split, path):
    rows = [
        {"id": pid, "file_path": image, "captions": []}
        for image, pid in zip(split.images, split.image_pids, strict=True)
    ]
    for image_index, caption in zip(split.caption_images, split.captions, strict=True):
        rows[image_index]["captions"].append(caption)
    write_json(path, rows)


def model_from_albef(record, config):
    import torch
    from models.model_person_search import ALBEF
    from models.tokenization_bert import BertTokenizer
    from models.vit import interpolate_pos_embed

    bert = record["bert"]
    tokenizer = BertTokenizer.from_pretrained(bert, local_files_only=True)
    model = ALBEF(text_encoder=bert, tokenizer=tokenizer, config=config)
    state = torch.load(record["albef"], map_location="cpu", weights_only=True)["model"]
    for name in ("visual_encoder", "visual_encoder_m"):
        key = f"{name}.pos_embed"
        state[key] = interpolate_pos_embed(state[key], getattr(model, name))
    # Dataset-specific queue IDs start empty. Restore only compatible pretrained weights.
    state.pop("idx_queue", None)
    state.pop("queue_ptr", None)
    missing, _ = model.load_state_dict(state, strict=False)
    for key in missing:
        if key not in {"idx_queue", "queue_ptr"} and not key.startswith(("prd_head.", "mrtd_head.")):
            raise RuntimeError(f"ALBEF checkpoint is missing an expected RaSa weight: {key}")
    return model, tokenizer


def rasa_config(record):
    from ruamel.yaml import YAML

    upstream = Path(record["rasa"])
    config = YAML(typ="safe", pure=True).load(upstream / "configs/PS_cuhk_pedes.yaml")
    config.update(image_res=record["image_res"], bert_config=str(upstream / "configs/config_bert.json"))
    config["schedular"]["epochs"] = record["epochs"]
    return config


def training_schedule(model, config):
    from optim import create_optimizer
    from scheduler import create_scheduler
    from utils import AttrDict

    optimizer = create_optimizer(AttrDict(config["optimizer"]), model)
    scheduler, _ = create_scheduler(AttrDict(config["schedular"]), optimizer)
    return optimizer, scheduler


def build_train(setup, config, output, *, workers):
    from dataset.ps_dataset import ps_train_dataset
    from torch.utils.data import DataLoader
    from torchvision import transforms

    from renderpedes.train.data import MEAN, STD, load_split
    from renderpedes.train.sampling import (
        SourceRatioSampler,
        caption_sources,
        parse_source_ratio,
        source_weights,
    )

    split = load_split(Path(setup["files"]["annotations"]["path"]), "train")
    train_path = output / "synthetic-train.local.json"
    materialize_rows(split, train_path)
    transform = transforms.Compose([
        transforms.Resize((config["image_res"],) * 2, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    sources = caption_sources(split)
    inputs = ([train_path], transform, setup["image_root"], config["max_words"],
              config["weak_pos_pair_probability"])
    dataset = ps_train_dataset(*inputs)
    recipe = setup["recipe"]
    weights, _ = source_weights(sources, parse_source_ratio(recipe["source_ratio"]))
    sampler = SourceRatioSampler(weights, recipe["draws"], recipe["seed"])
    return DataLoader(dataset, batch_size=config["batch_size_train"], sampler=sampler, num_workers=workers,
                      pin_memory=workers > 0, drop_last=True)


@contextmanager
def smooth_matching_loss(model, smoothing):
    from models import model_person_search

    functional = model_person_search.F
    logits = None
    matches = 0

    def capture(_module, _args, output):
        nonlocal logits
        logits = output

    class MatchingFunctional:
        def __getattr__(self, name):
            return getattr(functional, name)

        def cross_entropy(self, scores, labels, **kwargs):
            nonlocal matches
            if scores is logits:
                matches += 1
                kwargs["label_smoothing"] = smoothing
            return functional.cross_entropy(scores, labels, **kwargs)

    with model.itm_head.register_forward_hook(capture), patch.object(model_person_search, "F", MatchingFunctional()):
        yield
    if matches != 1:
        raise RuntimeError("Expected exactly one RaSa matching cross entropy per forward")


def training_losses(model, tokenizer, batch, device, config, alpha, *, itm_smoothing=0.0):
    import torch

    image, image_view, text, alternate, pids, replaced = batch
    if pids.unique().numel() < 2:
        raise ValueError("RaSa requires at least two identities per microbatch for negative mining")

    def tokens(captions):
        return tokenizer(list(captions), padding="longest", truncation=True,
                         max_length=config["max_words"], return_tensors="pt").to(device)

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        inputs = (image.to(device), image_view.to(device), tokens(text), tokens(alternate),
                  alpha, pids.to(device), replaced.to(device))
        if itm_smoothing:
            with smooth_matching_loss(model, itm_smoothing):
                return model(*inputs)
        return model(*inputs)


def validation_query_sources(dataset):
    from renderpedes.train.sampling import source_of

    sources = [
        source_of(row["file_path"])
        for row in dataset.ann
        for _ in row["captions"]
    ]
    if len(sources) != len(dataset.text) or set(sources) != {"gen", "synth"}:
        raise ValueError("Expected both sources in the mixed synthetic validation query order")
    return sources


def evaluate(model, tokenizer, split, image_root, config, record, device, *, rerank,
             compare_score_sum=False, count_dense_by_source=False, count_top_errors_by_source=False):
    import torch
    from torch.nn.functional import normalize
    from dataset import create_eval_dataset
    from renderpedes.train.metrics import retrieval_metrics
    from torch.utils.data import DataLoader

    if compare_score_sum and not rerank:
        raise ValueError("The score-sum comparison requires reranking")
    label, rows_path = split
    count_dense_by_source = count_dense_by_source or count_top_errors_by_source
    if count_dense_by_source and label != "synthetic-val":
        raise ValueError("Source counts require mixed synthetic validation")
    dataset = create_eval_dataset({
        **config, "test_file": str(rows_path), "test_image_root": str(image_root),
    })
    sources = validation_query_sources(dataset) if count_dense_by_source else None
    source_hits = Counter()
    source_errors = Counter()
    if count_top_errors_by_source:
        from renderpedes.train.sampling import source_of

        gallery_sources = [source_of(path) for path in dataset.image]
        if len(gallery_sources) != len(dataset) or set(gallery_sources) != set(sources):
            raise ValueError("Expected both sources in the mixed synthetic validation gallery")
    loader = DataLoader(dataset, batch_size=record["eval_batch"], num_workers=record["workers"])
    model.eval()
    dense_totals, rerank_totals, score_sum_totals = {}, {}, {}
    gallery_ids = torch.tensor(dataset.img2person)
    query_ids = torch.tensor(dataset.txt2person)
    gallery_embeddings, gallery_tokens = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for images, _ in loader:
            features = model.visual_encoder(images.to(device))
            gallery_embeddings.append(normalize(model.vision_proj(features[:, 0]).float()))
            if rerank:
                gallery_tokens.append(features.to(device="cpu", dtype=torch.bfloat16))
        gallery = torch.cat(gallery_embeddings)
        gallery_tokens = torch.cat(gallery_tokens) if rerank else None
        k = min(config["k_test"], len(dataset))
        for start in range(0, len(dataset.text), record["eval_batch"]):
            end = start + record["eval_batch"]
            tokens = tokenizer(dataset.text[start:end], padding="max_length", truncation=True,
                               max_length=config["max_words"], return_tensors="pt").to(device)
            features = model.text_encoder.bert(tokens.input_ids, attention_mask=tokens.attention_mask,
                                               mode="text").last_hidden_state
            embedding = normalize(model.text_proj(features[:, 0]).float())
            similarity = (embedding @ gallery.T).float().cpu()
            pids = query_ids[start:end]
            rank_one = [] if sources is not None else None
            rank_one_indices = [] if count_top_errors_by_source else None
            dense = retrieval_metrics(
                similarity, pids, gallery_ids, rank_one=rank_one, rank_one_indices=rank_one_indices,
            )
            for key, value in dense.items():
                dense_totals[key] = dense_totals.get(key, 0) + len(pids) * value
            if sources is not None:
                for source, correct in zip(sources[start:end], rank_one, strict=True):
                    source_hits[source] += correct
            if count_top_errors_by_source:
                for source, correct, index in zip(sources[start:end], rank_one, rank_one_indices, strict=True):
                    if not correct:
                        source_errors[source, gallery_sources[index]] += 1
            if rerank:
                top = similarity.topk(k, dim=1).indices
                score_sum = similarity.clone() if compare_score_sum else None
                ranks = torch.arange(k, 0, -1, dtype=similarity.dtype) + 2
                for row, indices in enumerate(top):
                    scores = []
                    for candidates in indices.split(record["fusion_batch"]):
                        image = gallery_tokens[candidates].to(device)
                        n = len(candidates)
                        output = model.text_encoder.bert(
                            encoder_embeds=features[row:row + 1].expand(n, -1, -1),
                            attention_mask=tokens.attention_mask[row:row + 1].expand(n, -1),
                            encoder_hidden_states=image,
                            encoder_attention_mask=torch.ones(image.shape[:2], device=device, dtype=torch.long),
                            return_dict=True, mode="fusion",
                        )
                        scores.append(model.itm_head(output.last_hidden_state[:, 0])[:, 1].float().cpu())
                    logits = torch.cat(scores)
                    order = indices[logits.argsort(descending=True, stable=True)]
                    # Keep the dense order outside the fusion candidate set.
                    similarity[row, order] = ranks
                    if score_sum is not None:
                        combined = logits + score_sum[row, indices]
                        combined_order = indices[combined.argsort(descending=True, stable=True)]
                        score_sum[row, combined_order] = ranks
                for key, value in retrieval_metrics(similarity, pids, gallery_ids).items():
                    rerank_totals[key] = rerank_totals.get(key, 0) + len(pids) * value
                if score_sum is not None:
                    for key, value in retrieval_metrics(score_sum, pids, gallery_ids).items():
                        score_sum_totals[key] = score_sum_totals.get(key, 0) + len(pids) * value
                if start % (record["eval_batch"] * 64) == 0:
                    print(f"{label}: fused {min(end, len(query_ids))}/{len(query_ids)} queries", flush=True)
    totals = {"dense": dense_totals, "fusion": rerank_totals}
    if compare_score_sum:
        totals["fusion_score_sum"] = score_sum_totals
    result = {mode: {key: value / len(query_ids) for key, value in values.items()}
              for mode, values in totals.items()}
    if sources is not None:
        result["dense_by_source"] = {
            source: {"queries": queries, "correct": source_hits[source]}
            for source, queries in Counter(sources).items()
        }
    if count_top_errors_by_source:
        result["dense_top_errors_by_source"] = {
            query_source: {
                gallery_source: source_errors[query_source, gallery_source]
                for gallery_source in sorted(set(gallery_sources))
            }
            for query_source in result["dense_by_source"]
        }
    return result


def verify(record):
    for filename, expected in record["pins"].items():
        path = Path(record["albef"]) if filename == "albef" else Path(record["bert"]) / filename
        if digest(path) != expected:
            raise ValueError(f"Pretraining input hash differs: {filename}")
    rasa = Path(record["rasa"])
    git = ["git", "-C", str(rasa)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != record["rasa_commit"]:
        raise ValueError("RaSa checkout differs from the pin")
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise ValueError("RaSa checkout must be clean")
    sys.path.append(str(rasa))


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rasa", "albef", "bert", "annotations", "image-root", "data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Verify files and initialize the model on CPU")
    args = parser.parse_args()
    record = json.loads((root / "configs/rasa.json").read_text())
    record.update({name: str(getattr(args, name).resolve()) for name in ("rasa", "albef", "bert")})
    verify(record)
    config = rasa_config(record)
    config["batch_size_train"] = record["microbatch"]
    from renderpedes.gen.guard import require_gen622_approval
    from renderpedes.train.data import BENCHMARKS, load_split, resolve_dataset
    import numpy as np
    import torch
    import torch.distributed as dist

    require_gen622_approval(args.annotations, args.image_root)
    recipe = record["recipe"]
    for set_seed in (torch.manual_seed, np.random.seed, random.seed):
        set_seed(recipe["seed"])
    model, tokenizer = model_from_albef(record, config)
    if args.check:
        training_schedule(model, config)
        print("Verified upstream weights, model initialization, and training schedule")
        return

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    setup = {"files": {"annotations": {"path": args.annotations}}, "image_root": str(args.image_root), "recipe": recipe}
    train = build_train(setup, config, output, workers=record["workers"])
    val_path = output / "synthetic-val.json"
    materialize_rows(load_split(args.annotations, "val"), val_path)
    device = torch.device("cuda")
    model.to(device)
    optimizer, scheduler = training_schedule(model, config)
    warmup = config["schedular"]["warmup_epochs"]
    checkpoint = output / "best.pt"
    results = {"validation": [], "test": {}}
    best_score, best_epoch = -math.inf, -1
    dist.init_process_group("nccl", init_method=(output / "nccl.rendezvous").as_uri(), rank=0, world_size=1)
    try:
        for epoch in range(record["epochs"]):
            model.train()
            train.sampler.set_epoch(epoch)
            if epoch:
                scheduler.step(epoch + warmup)
            optimizer.zero_grad(set_to_none=True)
            accumulation = record["accumulate"]
            for step, batch in enumerate(train, 1):
                alpha = config["alpha"] * (min(1.0, (step - 1) / len(train)) if not epoch else 1.0)
                losses = training_losses(model, tokenizer, batch, device, config, alpha)
                loss = sum(weight * value for weight, value in zip(config["weights"], losses, strict=True))
                if not loss.isfinite().item():
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {step}")
                group_size = min(accumulation, len(train) - ((step - 1) // accumulation) * accumulation)
                (loss / group_size).backward()
                if step % accumulation == 0 or step == len(train):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if not epoch and (step - 1) % 100 == 0 and (step - 1) <= warmup * 100:
                    scheduler.step((step - 1) // 100)
            scores = evaluate(model, tokenizer, ("synthetic-val", val_path), args.image_root, config, record, device, rerank=False)["dense"]
            results["validation"].append({"epoch": epoch + 1, **scores})
            write_json(output / "validation.json", results["validation"])
            if scores["R@1"] > best_score:
                best_score, best_epoch = scores["R@1"], epoch
                prefixes = ("visual_encoder.", "text_encoder.", "vision_proj.", "text_proj.", "itm_head.")
                torch.save({name: value for name, value in model.state_dict().items() if name.startswith(prefixes)}, checkpoint)
            if epoch - best_epoch >= recipe["patience"]:
                break

        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=False)
        model.requires_grad_(False)
        results.update(selected_epoch=best_epoch + 1, checkpoint_sha256=digest(checkpoint))
        for label in ("synthetic", *BENCHMARKS):
            ann, gallery, key = (args.annotations, args.image_root, None) if label == "synthetic" else resolve_dataset(
                label, args.data_root, args.annotations, args.image_root)
            split = load_split(ann, "test", key, image_root=gallery)
            if [len(split.images), len(split.captions)] != record["test_counts"][label]:
                raise ValueError(f"Unexpected test split size for {label}")
            path = output / f"{label}-test.json"
            materialize_rows(split, path)
            results["test"][label] = evaluate(model, tokenizer, (label, path), gallery, config, record, device, rerank=True)
            write_json(output / "results.json", results)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
