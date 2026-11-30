from renderpedes.dataset import Crop, parse_crop, sample_crops, split_of


def crops_for(identity: int, scenes: int, per_scene: int = 2) -> list[Crop]:
    return [
        Crop(identity, scene, camera, 100 + camera,
             f"rp/{identity:06d}_s{scene:02d}_c{camera:02d}_f{100 + camera:06d}.jpg")
        for scene in range(scenes)
        for camera in range(per_scene)
    ]


def test_parse_crop_reads_every_field():
    crop = parse_crop("randperson_subset/000123_s04_c02_f001104.jpg")
    assert (crop.identity, crop.scene, crop.camera, crop.frame) == (123, 4, 2, 1104)


def test_parse_crop_rejects_non_crops():
    assert parse_crop("randperson_subset_point.txt") is None


def test_splits_are_identity_disjoint_and_sized_like_cuhk_pedes():
    assert split_of(0) == "train"
    assert split_of(5999) == "train"
    assert split_of(6000) == "val"
    assert split_of(6999) == "val"
    assert split_of(7000) == "test"
    assert split_of(7999) == "test"


def test_sample_takes_four_crops_from_four_distinct_scenes():
    sampled = sample_crops(crops_for(1, scenes=8))
    assert len(sampled) == 4
    assert len({c.scene for c in sampled}) == 4


def test_sample_is_deterministic_under_a_seed():
    crops = crops_for(1, scenes=8)
    assert [c.file_path for c in sample_crops(crops, seed=7)] == [
        c.file_path for c in sample_crops(crops, seed=7)
    ]


def test_seeding_is_per_identity_so_a_growing_corpus_does_not_reshuffle():
    """Adding an identity must not change which crops an existing identity contributes."""
    one = sample_crops(crops_for(1, scenes=8))
    both = sample_crops(crops_for(1, scenes=8) + crops_for(2, scenes=8))
    assert [c.file_path for c in one] == [c.file_path for c in both if c.identity == 1]


def test_an_identity_too_thin_to_sample_is_an_error():
    try:
        sample_crops(crops_for(1, scenes=3))
    except ValueError as error:
        assert "spans only 3 scenes" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_within_a_scene_the_tallest_crop_wins(tmp_path):
    from PIL import Image

    from renderpedes.dataset import crop_height

    crops = crops_for(1, scenes=4, per_scene=3)
    for index, crop in enumerate(crops):
        path = tmp_path / crop.file_path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 50 + index * 10)).save(path)

    sampled = sample_crops(crops, corpus=tmp_path)
    assert len(sampled) == 4
    for crop in sampled:
        peers = [c for c in crops if c.scene == crop.scene]
        tallest = max(crop_height(c, tmp_path) for c in peers)
        assert crop_height(crop, tmp_path) == tallest


def test_without_a_corpus_selection_falls_back_to_the_seeded_choice():
    """Tests that have no images on disk must still be able to sample."""
    crops = crops_for(1, scenes=8)
    assert len(sample_crops(crops)) == 4
