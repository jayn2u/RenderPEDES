import json

from renderpedes.build import PUBLISHED_KEYS, build
from renderpedes.captioner import Caption
from renderpedes.dataset import Crop
from renderpedes.store import CaptionedCrop, CaptionStore


def record(file_path: str, identity: int, text: str = "a" * 5) -> CaptionedCrop:
    crop = Crop(identity, 1, 0, 10, file_path)
    captions = [Caption("garments", f"{text} garments", "raw1"), Caption("bearing", f"{text} bearing", "raw2")]
    return CaptionedCrop.build(crop, captions, model="m", prompt_version="v1", upscale=4, think=False)


def test_published_records_carry_exactly_the_cuhk_pedes_keys(tmp_path):
    store = CaptionStore(tmp_path / "captions.jsonl")
    store.append(record("rp/000000_s01_c00_f000010.jpg", 0))
    build(store, tmp_path / "out")

    published = json.loads((tmp_path / "out" / "randperson_reid_raw.json").read_text())
    assert set(published[0]) == set(PUBLISHED_KEYS)
    assert published[0]["id"] == 0
    assert len(published[0]["captions"]) == 2


def test_provenance_lands_in_the_sidecar_not_the_published_file(tmp_path):
    store = CaptionStore(tmp_path / "captions.jsonl")
    store.append(record("rp/000000_s01_c00_f000010.jpg", 0))
    build(store, tmp_path / "out")

    sidecar = [json.loads(line) for line in (tmp_path / "out" / "randperson_meta.jsonl").read_text().splitlines()]
    assert sidecar[0]["model"] == "m"
    assert sidecar[0]["scene"] == 1
    assert "captions" not in sidecar[0]


def test_a_crop_written_twice_collapses_to_the_later_record(tmp_path):
    store = CaptionStore(tmp_path / "captions.jsonl")
    path = "rp/000000_s01_c00_f000010.jpg"
    store.append(record(path, 0, text="first"))
    store.append(record(path, 0, text="second"))

    counts = build(store, tmp_path / "out")
    assert counts["images"] == 1
    assert counts["duplicates_collapsed"] == 1
    published = json.loads((tmp_path / "out" / "randperson_reid_raw.json").read_text())
    assert published[0]["captions"][0].startswith("second")


def test_resume_skips_what_is_already_stored(tmp_path):
    store = CaptionStore(tmp_path / "captions.jsonl")
    store.append(record("rp/000000_s01_c00_f000010.jpg", 0))
    assert store.done() == {"rp/000000_s01_c00_f000010.jpg"}


def test_a_line_torn_by_a_kill_is_ignored_rather_than_fatal(tmp_path):
    store = CaptionStore(tmp_path / "captions.jsonl")
    store.append(record("rp/000000_s01_c00_f000010.jpg", 0))
    with store.path.open("a") as handle:
        handle.write('{"file_path": "rp/000001_s0')  # killed mid-write
    assert store.done() == {"rp/000000_s01_c00_f000010.jpg"}
    assert len(store.read()) == 1
