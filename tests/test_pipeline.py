"""Regression tests for consequential recognition failures."""

import math

import pytest
from PIL import Image

from resistor_ocr.decoder import decode
from resistor_ocr.pipeline import Config, decide, predict


@pytest.fixture
def crop():
    image = Image.new("RGB", (80, 40), "black")
    for x in range(20, 60):
        for y in range(15, 25):
            image.putpixel((x, y), (255, 255, 255))
    return image


def token(text="103", confidence=0.9):
    return [{"text": text, "confidence": confidence}]


@pytest.mark.parametrize(
    "code,ohms", [("103", "10000"), ("3303", "330000"), ("4R7", "4.7"), ("0", "0")]
)
def test_decode_nominal(code, ohms):
    assert decode(code)["ohms"] == ohms


@pytest.mark.parametrize("code", ["1O3", "01A", "10", "10 3", ""])
def test_unsupported_does_not_guess(code):
    assert decode(code)["ohms"] is None


def test_conflicting_codes_abstain(crop):
    responses = iter([token("103"), token("102")])
    result = predict(crop, lambda _: next(responses), Config())
    assert result["status"] == "abstain"
    assert result["reason"] == "codes_disagree"


def test_same_wrong_prediction_can_pass_agreement(crop):
    # Agreement is a heuristic, not a proof of correctness.
    assert predict(crop, lambda _: token("222"), Config())["code"] == "222"


def test_low_confidence_blocks_matching_code(crop):
    responses = iter([token(confidence=0.69), token()])
    assert predict(crop, lambda _: next(responses), Config())["status"] == "abstain"


def test_tiny_or_flat_image_never_calls_model():
    def unexpected(_):
        pytest.fail("Model should not be called")

    for image in [Image.new("RGB", (10, 8)), Image.new("RGB", (80, 40), "gray")]:
        assert predict(image, unexpected, Config())["status"] == "abstain"


def test_multiple_tokens_and_nonfinite_confidence():
    assert decide(token() + token(), 0.7)["reason"] == "multiple_tokens"
    assert decide(token(confidence=math.nan), 0.7)["reason"] == "low_confidence"
    with pytest.raises(ValueError):
        Config(confidence=math.nan)
