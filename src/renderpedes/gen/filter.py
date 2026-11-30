from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .fingerprint import StaleError, canonical_sha, check_meta, sha256_file
from .generate import read_sidecar

DETECTOR = ("PekingU/rtdetr_r50vd_coco_o365", "457857cec8ac28ddede40ecee9eed2beca321af8")
POSE = ("usyd-community/vitpose-base-simple", "a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45")
PERSON_SCORE = 0.5
COMPANION_HEIGHT = 0.3
KEYPOINT_SCORE = 0.3
HEAD = (0, 1, 2, 3, 4)
BODY = (5, 6, 11, 12, 13, 14, 15, 16)
MARGIN = 0.06
MIN_HEIGHT = 128


def decide(boxes: list[list[float]], scores: list[float], keypoint_scores: list[float] | None, size: tuple[int, int]) -> tuple[bool, str]:
    people = [box for box, score in zip(boxes, scores) if score >= PERSON_SCORE]
    if not people:
        return False, "no_person"
    tallest = max(box[3] - box[1] for box in people)
    if sum((box[3] - box[1]) >= COMPANION_HEIGHT * tallest for box in people) != 1:
        return False, "multiple_people"
    if tallest < MIN_HEIGHT:
        return False, "too_small"
    if keypoint_scores is None:
        return False, "no_pose"
    if any(keypoint_scores[index] < KEYPOINT_SCORE for index in BODY):
        return False, "body_keypoints_missing"
    if max(keypoint_scores[index] for index in HEAD) < KEYPOINT_SCORE:
        return False, "head_missing"
    return True, "kept"


def main_box(boxes: list[list[float]], scores: list[float]) -> list[float] | None:
    people = [box for box, score in zip(boxes, scores) if score >= PERSON_SCORE]
    return max(people, key=lambda box: box[3] - box[1]) if people else None


def crop_box(box: list[float], size: tuple[int, int], margin: float = MARGIN) -> tuple[int, int, int, int]:
    width, height = size
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    return max(0, round(x0 - dx)), max(0, round(y0 - dy)), min(width, round(x1 + dx)), min(height, round(y1 + dy))


class Filter:
    def __init__(self, device: str = "cuda"):
        from .models import ensure_model

        ensure_model(*DETECTOR)
        ensure_model(*POSE)
        import torch
        from transformers import AutoProcessor, RTDetrForObjectDetection, RTDetrImageProcessor, VitPoseForPoseEstimation

        self.torch = torch
        self.device = device
        self.det_processor = RTDetrImageProcessor.from_pretrained(DETECTOR[0], local_files_only=True, revision=DETECTOR[1])
        self.detector = RTDetrForObjectDetection.from_pretrained(DETECTOR[0], local_files_only=True, revision=DETECTOR[1]).to(device).eval()
        self.person_label = next(index for index, label in self.detector.config.id2label.items() if label == "person")
        self.pose_processor = AutoProcessor.from_pretrained(POSE[0], local_files_only=True, revision=POSE[1])
        self.pose = VitPoseForPoseEstimation.from_pretrained(POSE[0], local_files_only=True, revision=POSE[1]).to(device).eval()

    def __call__(self, images):
        torch = self.torch
        with torch.inference_mode():
            inputs = self.det_processor(images=images, return_tensors="pt").to(self.device)
            outputs = self.detector(**inputs)
            sizes = torch.tensor([(image.height, image.width) for image in images], device=self.device)
            detections = self.det_processor.post_process_object_detection(outputs, target_sizes=sizes, threshold=0.3)
            results = []
            pose_images, pose_boxes, owners = [], [], []
            for index, (image, detection) in enumerate(zip(images, detections)):
                keep = detection["labels"] == self.person_label
                boxes = detection["boxes"][keep].float().cpu().tolist()
                scores = detection["scores"][keep].float().cpu().tolist()
                box = main_box(boxes, scores)
                results.append({"boxes": [[round(v, 1) for v in b] for b in boxes], "scores": [round(s, 3) for s in scores], "box": box, "keypoint_scores": None})
                if box is not None:
                    pose_images.append(image)
                    pose_boxes.append([[box[0], box[1], box[2] - box[0], box[3] - box[1]]])
                    owners.append(index)
            if pose_images:
                inputs = self.pose_processor(pose_images, boxes=pose_boxes, return_tensors="pt").to(self.device)
                outputs = self.pose(**inputs)
                poses = self.pose_processor.post_process_pose_estimation(outputs, boxes=pose_boxes)
                for owner, pose in zip(owners, poses):
                    results[owner]["keypoint_scores"] = [round(v, 3) for v in pose[0]["scores"].float().cpu().tolist()]
            return results


def filter_fingerprint(jobs_path: Path, quality: int) -> str:
    return canonical_sha({"detector": DETECTOR, "pose": POSE, "specs_sha256": sha256_file(jobs_path), "quality": quality, "detection_threshold": 0.3,
                          "person_score": PERSON_SCORE, "companion_height": COMPANION_HEIGHT, "keypoint_score": KEYPOINT_SCORE,
                          "head": HEAD, "body": BODY, "margin": MARGIN, "min_height": MIN_HEIGHT})


def run_filter(jobs_path: Path, gen_dir: Path, *, batch_size: int = 16, device: str = "cuda", quality: int = 95) -> dict:
    from PIL import Image

    payload = json.loads(Path(jobs_path).read_text(encoding="utf-8"))
    gen_dir = Path(gen_dir)
    crop_dir = gen_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    log_path = gen_dir / "filter.jsonl"
    rows = {}
    if log_path.exists():
        rows = {row["file"]: row for row in (json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())}
    check_meta(gen_dir / "filter_fingerprint.json", filter_fingerprint(jobs_path, quality), bool(rows), "filter")
    image_dir = gen_dir / "images"
    todo = []
    for job in payload["jobs"]:
        if not (image_dir / job["file"]).is_file():
            continue
        image_fp = read_sidecar(image_dir, job)
        if image_fp is None:
            raise StaleError(f"Image {job['file']} has no generation fingerprint sidecar")
        if job["file"] in rows:
            if rows[job["file"]].get("image_fp") != image_fp:
                raise StaleError(f"Filter result for {job['file']} was computed on a different image (fingerprint mismatch)")
        else:
            todo.append((job, image_fp))
    if todo:
        model = Filter(device)
        with log_path.open("a", encoding="utf-8") as log:
            for offset in range(0, len(todo), batch_size):
                batch = todo[offset:offset + batch_size]
                images = [Image.open(image_dir / job["file"]).convert("RGB") for job, _ in batch]
                for (job, image_fp), image, result in zip(batch, images, model(images)):
                    keep, reason = decide(result["boxes"], result["scores"], result["keypoint_scores"], image.size)
                    record = {"file": job["file"], "id": job["id"], "image_index": job["image_index"], "keep": keep, "reason": reason, "image_fp": image_fp, **result}
                    if keep:
                        box = crop_box(result["box"], image.size)
                        record["crop"] = list(box)
                        image.crop(box).save(crop_dir / job["file"], quality=quality)
                    log.write(json.dumps(record) + "\n")
                log.flush()
    return summarize(payload, log_path)


def summarize(payload: dict, log_path: Path) -> dict:
    from .spec import ATTRIBUTES

    specs = {spec["id"]: spec for spec in payload["specs"]}
    records = [json.loads(line) for line in Path(log_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    reasons: dict[str, int] = defaultdict(int)
    per_attribute: dict[str, dict[str, list[int]]] = {name: defaultdict(lambda: [0, 0]) for name in ATTRIBUTES}
    per_view: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    jobs = {job["file"]: job for job in payload["jobs"]}
    for record in records:
        reasons[record["reason"]] += 1
        spec = specs[record["id"]]
        for name in ATTRIBUTES:
            cell = per_attribute[name][spec[name]]
            cell[0] += record["keep"]
            cell[1] += 1
        view = per_view[jobs[record["file"]]["view"]]
        view[0] += record["keep"]
        view[1] += 1
    kept = sum(record["keep"] for record in records)
    ids_kept = defaultdict(int)
    for record in records:
        ids_kept[record["id"]] += record["keep"]
    rate = lambda cell: {"kept": cell[0], "total": cell[1], "rate": round(cell[0] / cell[1], 4) if cell[1] else None}
    return {
        "images": len(records),
        "kept": kept,
        "keep_rate": round(kept / len(records), 4) if records else None,
        "reasons": dict(sorted(reasons.items())),
        "ids_with_2": sum(count == 2 for count in ids_kept.values()),
        "ids_with_1": sum(count == 1 for count in ids_kept.values()),
        "ids_with_0": sum(count == 0 for count in ids_kept.values()),
        "per_attribute": {name: {value: rate(cell) for value, cell in sorted(values.items())} for name, values in per_attribute.items()},
        "per_view": {value: rate(cell) for value, cell in sorted(per_view.items())},
    }
