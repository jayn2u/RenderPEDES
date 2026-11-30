from __future__ import annotations

import json
import time
from pathlib import Path

from .fingerprint import StaleError, canonical_sha

GENERATORS = {
    "z-image-turbo": ("Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6"),
    "flux-schnell": ("black-forest-labs/FLUX.1-schnell", "741f7c3ce8b383c54771c7003378a50191e9efe9"),
}
FLUX_PATTERNS = ["README.md", "model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*", "tokenizer_2/*", "transformer/*", "vae/*"]
STEPS = {"z-image-turbo": 9, "flux-schnell": 4}


def job_fingerprint(job: dict, generator: str, height: int, width: int) -> str:
    repo, revision = GENERATORS[generator]
    return canonical_sha({"prompt": job["prompt"], "seed": job["seed"], "generator": generator, "repo": repo, "revision": revision,
                          "height": height, "width": width, "steps": STEPS[generator], "guidance_scale": 0.0})


def sidecar(image_dir: Path, job: dict) -> Path:
    return Path(image_dir) / f"{job['file']}.fp"


def read_sidecar(image_dir: Path, job: dict) -> str | None:
    path = sidecar(image_dir, job)
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def stale_jobs(jobs: list[dict], image_dir: Path, fingerprint) -> list[dict]:
    return [job for job in jobs if (Path(image_dir) / job["file"]).is_file() and read_sidecar(image_dir, job) != fingerprint(job)]


def pending_jobs(jobs: list[dict], image_dir: Path, fingerprint, start: int = 0, end: int | None = None, regenerate: bool = False) -> list[dict]:
    selected = jobs[start:end]
    stale = stale_jobs(selected, image_dir, fingerprint)
    if stale and not regenerate:
        raise StaleError(f"{len(stale)} existing images do not match their job fingerprint (first: {stale[0]['file']}); rerun with --regenerate to replace them")
    redo = {job["file"] for job in stale}
    return [job for job in selected if job["file"] in redo or not (Path(image_dir) / job["file"]).is_file()]


def load_pipeline(generator: str, device: str = "cuda", offload: bool = False):
    from .models import ensure_model

    repo, revision = GENERATORS[generator]
    ensure_model(repo, revision)
    import torch

    if generator == "z-image-turbo":
        from diffusers import ZImagePipeline

        pipe = ZImagePipeline.from_pretrained(repo, local_files_only=True, revision=revision, torch_dtype=torch.bfloat16, low_cpu_mem_usage=False)
    else:
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(repo, local_files_only=True, revision=revision, torch_dtype=torch.bfloat16)
    if offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(jobs_path: Path, out_dir: Path, *, generator: str = "z-image-turbo", start: int = 0, end: int | None = None,
             batch_size: int = 4, height: int = 1024, width: int = 512, device: str = "cuda", quality: int = 95, offload: bool = False, regenerate: bool = False) -> dict:
    import torch

    payload = json.loads(Path(jobs_path).read_text(encoding="utf-8"))
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = lambda job: job_fingerprint(job, generator, height, width)
    todo = pending_jobs(payload["jobs"], image_dir, fingerprint, start, end, regenerate)
    for job in stale_jobs(todo, image_dir, fingerprint):
        (image_dir / job["file"]).unlink()
        sidecar(image_dir, job).unlink(missing_ok=True)
    log_path = out_dir / f"generate_{start}_{end}.jsonl"
    stats = {"generator": generator, "repo": GENERATORS[generator][0], "revision": GENERATORS[generator][1], "height": height, "width": width,
             "steps": STEPS[generator], "batch_size": batch_size, "start": start, "end": end, "todo": len(todo), "generated": 0}
    if not todo:
        return stats
    pipe = load_pipeline(generator, device, offload)
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        for offset in range(0, len(todo), batch_size):
            batch = todo[offset:offset + batch_size]
            tick = time.time()
            generators = [torch.Generator(device).manual_seed(job["seed"]) for job in batch]
            images = pipe(prompt=[job["prompt"] for job in batch], height=height, width=width, num_inference_steps=STEPS[generator],
                          guidance_scale=0.0, generator=generators).images
            for job, image in zip(batch, images):
                target = image_dir / job["file"]
                partial = target.with_suffix(".part.jpg")
                image.save(partial, quality=quality)
                sidecar(image_dir, job).write_text(fingerprint(job) + "\n", encoding="utf-8")
                partial.replace(target)
            stats["generated"] += len(batch)
            log.write(json.dumps({"files": [job["file"] for job in batch], "seconds": round(time.time() - tick, 3),
                                  "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20), "time": time.time()}) + "\n")
            log.flush()
    stats["seconds"] = round(time.time() - began, 1)
    stats["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    stats["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    return stats
