from __future__ import annotations

import importlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from .fingerprint import canonical_sha, check_meta, sha256_dir, sha256_file

CAPTIONER = ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5")
MAX_PIXELS = 256 * 28 * 28
EXTRACT_TOKENS = 320
CAPTION_TOKENS = 160


def json_object(text: str) -> str:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start >= 0 and end > start else text


class QwenVL:
    def __init__(self, device: str = "cuda", max_pixels: int = MAX_PIXELS):
        from .models import ensure_model

        ensure_model(*CAPTIONER)
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(CAPTIONER[0], local_files_only=True, revision=CAPTIONER[1], min_pixels=64 * 28 * 28, max_pixels=max_pixels)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(CAPTIONER[0], local_files_only=True, revision=CAPTIONER[1], torch_dtype=torch.bfloat16,
                                                                        attn_implementation="sdpa").to(device).eval()

    def batch(self, prompts: list[str], images, *, temperature: float, seed: int, max_new_tokens: int) -> list[str]:
        torch = self.torch
        texts = [self.processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
                                                    tokenize=False, add_generation_prompt=True) for prompt in prompts]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.device)
        torch.manual_seed(seed)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0, temperature=temperature, top_p=0.95)
        trimmed = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)


def _load_jsonl(path: Path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["file"]] = row
    return rows


def load_spec(module, prompt_spec: str | None):
    if prompt_spec is None:
        return module.SPEC
    return getattr(importlib.import_module("renderpedes.caption_prompts"), prompt_spec)


def caption_fingerprint(module, prompt_module: str, prompt_spec: str | None, spec, files_by_id: dict, *, seed: int, count: int, rounds: int) -> str:
    prompts = importlib.import_module("renderpedes.caption_prompts")
    return canonical_sha({"prompt_module": prompt_module, "prompt_spec": prompt_spec, "prompt_version": spec.version,
                          "module_sha256": sha256_file(module.__file__), "prompts_sha256": sha256_file(prompts.__file__),
                          "runtime_sha256": sha256_dir(Path(module.__file__).resolve().parents[1]),
                          "captioner": CAPTIONER, "seed": seed, "count": count, "rounds": rounds, "max_pixels": MAX_PIXELS,
                          "extract_tokens": EXTRACT_TOKENS, "caption_tokens": CAPTION_TOKENS,
                          "files_sha256": canonical_sha({str(pid): files for pid, files in sorted(files_by_id.items())})})


def run_captions(files_by_id: dict[int, list[str]], crop_dir: Path, out_dir: Path, *, prompt_module: str, prompt_spec: str | None = None,
                 batch_size: int = 16, device: str = "cuda", seed: int = 0, count: int = 2, rounds: int = 4) -> dict:
    from PIL import Image

    module = importlib.import_module(prompt_module)
    spec = load_spec(module, prompt_spec)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_path, caption_path = out_dir / "attributes.jsonl", out_dir / "captions.jsonl"
    fp = caption_fingerprint(module, prompt_module, prompt_spec, spec, files_by_id, seed=seed, count=count, rounds=rounds)
    check_meta(out_dir / "caption_fingerprint.json", fp, extract_path.exists() or caption_path.exists(), "caption")
    extracted, captioned = _load_jsonl(extract_path), _load_jsonl_keys(caption_path)
    files = [file for pid in sorted(files_by_id) for file in files_by_id[pid]]
    model = None
    began = time.time()

    def load(file):
        return Image.open(Path(crop_dir) / file).convert("RGB")

    for attempt in range(rounds):
        todo = [file for file in files if file not in extracted or (extracted[file]["attributes"] is None and extracted[file]["tries"] < rounds)]
        if not todo:
            break
        model = model or QwenVL(device)
        with extract_path.open("a", encoding="utf-8") as log:
            for offset in range(0, len(todo), batch_size):
                batch = todo[offset:offset + batch_size]
                raws = model.batch([spec.extract_prompt] * len(batch), [load(file) for file in batch], temperature=spec.extract_temperature,
                                   seed=module.stable_seed(seed, batch[0], "extract", attempt), max_new_tokens=EXTRACT_TOKENS)
                for file, raw in zip(batch, raws):
                    try:
                        attributes, error = module.parse_attributes(json_object(raw)), None
                    except module.AttributeParseError as failure:
                        attributes, error = None, str(failure)
                    row = {"file": file, "attributes": attributes, "raw": raw, "error": error, "tries": extracted.get(file, {}).get("tries", 0) + 1}
                    extracted[file] = row
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
    voted = {}
    for pid, group in files_by_id.items():
        voted[pid] = module.vote_identity([extracted.get(file, {}).get("attributes") for file in group])
    jobs = []
    for pid, group in files_by_id.items():
        for file in group:
            attributes = extracted.get(file, {}).get("attributes")
            if attributes is None:
                continue
            for plan in module.plan_captions(file, voted[pid], seed=seed, count=count, spec=spec):
                key = f"{file}#{plan.slot}"
                if key not in captioned or (captioned[key].get("failed") and captioned[key]["tries"] < rounds):
                    required = module.prompt_attributes(attributes, voted[pid], plan.include_pose, spec.omit_fields)
                    jobs.append((key, file, plan, module.caption_prompt(plan, attributes, voted[pid], spec), voted[pid]["gender"], required))
    for attempt in range(rounds):
        if not jobs:
            break
        model = model or QwenVL(device)
        retry = []
        with caption_path.open("a", encoding="utf-8") as log:
            for offset in range(0, len(jobs), batch_size):
                batch = jobs[offset:offset + batch_size]
                raws = model.batch([job[3] for job in batch], [load(job[1]) for job in batch], temperature=spec.caption_temperature,
                                   seed=batch[0][2].seed + attempt, max_new_tokens=CAPTION_TOKENS)
                for job, raw in zip(batch, raws):
                    key, file, plan, prompt, gender, required = job
                    text = module.clean_caption(raw)
                    try:
                        text, failed, error = module.validate_caption(text, plan.length, gender, spec, plan, required), False, None
                    except module.CaptionError as failure:
                        failed, error = True, str(failure)
                    tries = captioned.get(key, {}).get("tries", 0) + 1
                    row = {"file": file, "key": key, "slot": plan.slot, "style": plan.style, "length": plan.length, "subject": plan.subject, "include_pose": plan.include_pose,
                           "text": text or None, "raw": raw, "failed": failed, "error": error, "tries": tries}
                    captioned[key] = row
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if failed and tries < rounds:
                        retry.append(job)
                log.flush()
        jobs = retry
    (out_dir / "voted.json").write_text(json.dumps({str(pid): vote for pid, vote in sorted(voted.items())}, ensure_ascii=False) + "\n", encoding="utf-8")
    per_file = defaultdict(list)
    for row in captioned.values():
        if row["text"]:
            per_file[row["file"]].append((row["slot"], row["text"], row["failed"]))
    return {
        "prompt_module": prompt_module,
        "prompt_version": spec.version,
        "fingerprint": fp,
        "captioner": CAPTIONER[0],
        "revision": CAPTIONER[1],
        "images": len(files),
        "attributes_ok": sum(row["attributes"] is not None for row in extracted.values()),
        "captions": sum(len(items) for items in per_file.values()),
        "captions_failed_validation": sum(row["failed"] for row in captioned.values()),
        "seconds": round(time.time() - began, 1),
    }


def collect_captions(out_dir: Path, keep_failed: bool = False) -> dict[str, list[str]]:
    rows = _load_jsonl_keys(Path(out_dir) / "captions.jsonl")
    result = defaultdict(list)
    for row in sorted(rows.values(), key=lambda item: (item["file"], item["slot"])):
        if row["text"] and (keep_failed or not row["failed"]):
            result[row["file"]].append(row["text"])
    return dict(result)


def _load_jsonl_keys(path: Path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["key"]] = row
    return rows
