import pytest
from PIL import Image, ImageDraw


@pytest.fixture
def crop():
    image = Image.new("RGB", (80, 40), "black")
    ImageDraw.Draw(image).rectangle((20, 15, 60, 25), fill="white")
    return image
