import hashlib
import json
import math
import random
from pathlib import Path


def select_train_ids(train_ids, persona="both", fraction=1.0, seed=0):
    if persona not in ("both", "0", "1"):
        raise ValueError("train persona must be both, 0 or 1")
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("train id fraction must be in (0, 1]")
    ids = sorted(set(train_ids))
    count = round(fraction * len(ids))
    if not count:
        raise ValueError("train id fraction keeps zero ids")
    chosen = ids if fraction == 1.0 else sorted(random.Random(seed).sample(ids, count))
    return chosen, {
        "ids_count": len(chosen),
        "ids_sha256": hashlib.sha256(json.dumps(chosen).encode()).hexdigest(),
        "persona": persona,
        "id_fraction": fraction,
        "id_seed": seed,
    }


def load_training_split(annotations, image_key=None, persona="both", fraction=1.0, seed=0, loader=None):
    from .data import Split, load_split

    records = [record for record in json.loads(Path(annotations).read_text()) if record["split"] == "train"]
    ids, metadata = select_train_ids((int(record["id"]) for record in records), persona, fraction, seed)
    if persona != "both" and any(len(record["captions"]) != 2 for record in records):
        raise ValueError("train persona selection requires exactly 2 captions per training record")
    chosen = set(ids)
    keep = None if fraction == 1.0 else {record["id"] for record in records if int(record["id"]) in chosen}
    train = (loader or load_split)(annotations, "train", image_key, ids=keep)
    if persona != "both":
        positions = [index for index in range(len(train.captions)) if index % 2 == int(persona)]
        train = Split(train.images, train.image_pids, [train.captions[i] for i in positions],
                      [train.caption_pids[i] for i in positions], [train.caption_images[i] for i in positions])
    return train, metadata
