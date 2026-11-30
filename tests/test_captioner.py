import pytest

from renderpedes.captioner import MAX_WORDS, MIN_WORDS, PERSONAS, CaptionError, _clean, _validate


def test_the_two_personas_ask_for_different_things():
    garments, bearing = PERSONAS["garments"], PERSONAS["bearing"]
    assert garments != bearing
    assert "footwear" in garments and "footwear" not in bearing
    assert "posture" in bearing and "posture" not in garments


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('  "A man in a red coat."  ', "A man in a red coat."),
        ("Caption: A man in a red coat.", "A man in a red coat."),
        ("Description:\nA man in a red coat.", "A man in a red coat."),
    ],
)
def test_clean_strips_the_wrappers_models_add(raw, expected):
    assert _clean(raw) == expected


def test_a_caption_shorter_than_cuhk_pedes_minimum_is_a_failure():
    with pytest.raises(CaptionError, match="too short"):
        _validate(" ".join(["word"] * (MIN_WORDS - 1)))


def test_a_runaway_caption_is_a_failure():
    with pytest.raises(CaptionError, match="too long"):
        _validate(" ".join(["word"] * (MAX_WORDS + 1)))


def test_a_caption_in_range_passes_through_unchanged():
    text = " ".join(["word"] * 24)
    assert _validate(text) == text
